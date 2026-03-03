import torch
import numpy as np
import math
from collections import deque
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from torch_geometric.data import Data, Batch 
# 导入 GINEConv 并保留 GCNConv 以防需要
from torch_geometric.nn import GCNConv, global_add_pool, GINEConv 
import torch.nn.functional as F
from rdkit.Chem import Crippen, SanitizeMol, SanitizeFlags, QED
from mordred import Calculator, descriptors
import logging
import random

# --------------------------
# Configuration & Fragments
# --------------------------
FRAGMENTS = {
    0: {'name': 'C',       'smiles': 'C',        'attach_idx': 0},
    1: {'name': 'Ether',   'smiles': 'COC',        'attach_idx': 0},
    2: {'name': 'C_Ester', 'smiles': 'CC(=O)OC',   'attach_idx': 0},
    3: {'name': 'O_Ester', 'smiles': 'CC(=O)OC',   'attach_idx': 4},
    4: {'name': 'ph',   'smiles': 'c1ccccc1',   'attach_idx': 0},
    5: {'name': 'C6',   'smiles': 'C1CCCCC1',   'attach_idx': 0},
}

NUM_FRAGMENTS = len(FRAGMENTS)

# --------------------------
# Fragment Count Utility 
# --------------------------
PENALTY_STRENGTH_K = 0.0

def count_fragment_types(mol: Chem.Mol) -> dict:
    """
    统计分子中 Ether (C-O-C) 和 Ester (C(=O)O) 单元的总数量。
    """
    if mol is None:
        return {'Ether': 0, 'Ester': 0}

    # 1. 酯基 (Ester): 核心结构 C(=O)O
    ester_matches = mol.GetSubstructMatches(Chem.MolFromSmarts('C(=O)O'))
    num_ester = len(ester_matches)

    # 2. 醚基 (Ether): C-O-C
    ether_smarts = Chem.MolFromSmarts('C-O-C')
    ether_matches = mol.GetSubstructMatches(ether_smarts)

    num_ether = 0

    for match in ether_matches:
        o_idx = match[1]
        o_atom = mol.GetAtomWithIdx(o_idx)

        if o_atom.IsInRing():
            continue

        is_ester_oxygen = False
        for ester_match in ester_matches:
            if o_idx == ester_match[2]: 
                is_ester_oxygen = True
                break

        if not is_ester_oxygen:
            num_ether += 1

    return {
        'Ether': num_ether,
        'Ester': num_ester
    }


# 原子配置：用于判断最大成键数
ATOM_CONFIG = { 
    'C': {'num': 6, 'max_bonds': 4},
    'O': {'num': 8, 'max_bonds': 2},
}


# --------------------------
# 20D Atom Feature Utility
# --------------------------
def one_hot_encoding(x, allowable_set):
    """通用的一键编码函数"""
    if x not in allowable_set:
        x = allowable_set[-1] 
    return [x == s for s in allowable_set]


def atom_features_enhanced(atom: Chem.Atom) -> list:
    """
    提取单个 RDKit 原子的增强特征，总计 20 维。
    """
    # 1. Atom Type (C, N, O, F, Other) - 5 dims
    features = one_hot_encoding(atom.GetSymbol(), ['C', 'N', 'O', 'F', 'Other']) 
    
    # 2. Degree (连接的非 H 重原子数 0 到 5) - 6 dims
    features += one_hot_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5]) 
    
    # 3. Formal Charge (-1, 0, 1) - 3 dims
    features += one_hot_encoding(atom.GetFormalCharge(), [-1, 0, 1]) 
    
    # 4. Aromaticity (是否为芳香环的一部分) - 1 dim
    features.append(atom.GetIsAromatic())
    
    # 5. Implicit H Count (隐式连接的 H 原子数 0 到 3) - 4 dims
    features += one_hot_encoding(atom.GetImplicitValence(), [0, 1, 2, 3]) 
    
    # 6. Is in Ring (是否为任何环的一部分) - 1 dim
    features.append(atom.IsInRing())
    
    return [float(f) for f in features] 


# --- Normalization/Objective Functions (Unchanged) ---
def normalize_value(value, minv, maxv):
    """通用归一化函数"""
    if value < minv:
        return 0.0
    elif value > maxv:
        return 1.0
    else:
        return (value - minv) / (maxv - minv)


def calculate_logP_norm(mol):
    """计算并归一化 LogP (目标范围 -2.0 到 10.0)"""
    try:
        value = Crippen.MolLogP(mol)
    except Exception:
        return 0.0
    # 假设 LogP 越低越好，所以用 1 - norm
    return normalize_value(value, -2.0, 15.0)

def calculate_logP_target(mol):
    target = 6.0
    norm_min = -2.0
    norm_max = 15.0 
    target_norm = (target - norm_min) / (norm_max - norm_min)
    value = Crippen.MolLogP(mol)

    value_norm = normalize_value(value, norm_min,norm_max) 

    return 1 - abs(target_norm - value_norm) 

def calculate_reward(mol, config):
    #  return calculate_logP_norm(mol)
    return calculate_logP_target(mol)


def calculate_QED_target(mol):
    if mol is None:
        return 0.0
    else:
        value =  QED.qed(mol)
        target = 0.8
        return 1 - abs(target - value) 


def calculate_aggregated_reward(mol, config):
    """
    计算加权和形式的多目标奖励：w_LogP * LogP + w_QED * QED
    """
    if mol is None:
        return 0.0

    norm_logp = calculate_logP_target(mol)
    norm_qed = calculate_QED_target(mol)

    w_logp = config.get("logp_weight", 0.5)
    w_qed = config.get("qed_weight", 0.5)

    return w_logp * norm_logp + w_qed * norm_qed


def calculate_multi_objective_values(mol):
    """计算并返回 (LogP_norm, QED_norm) 元组"""
    return calculate_logP_target(mol), calculate_QED_target(mol)


def build_log():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('alphamol_multi_frag.log'),
            logging.StreamHandler()
        ]
    )
    log = logging.getLogger(__name__)
    return log


def init_methane():
    """Initialize methane molecule as starting point (SMILES: 'C')"""
    return Chem.MolFromSmiles("C")

# --------------------------
# Action Logic (Unchanged)
# --------------------------

def get_valid_actions(smi) -> list[tuple[int, int]]:
    """
    获取合法动作。
    Action 格式: (target_atom_idx, fragment_type_idx)
    """
    valid_actions = []
    mol = Chem.MolFromSmiles(smi)
    
    for atom in mol.GetAtoms():
        target_idx = atom.GetIdx()
        
        current_bonds = atom.GetExplicitValence() 
        # 简化检查，确保连接后不会立刻超过最大价键
        if current_bonds >= atom.GetTotalValence():
            continue
        
        for frag_idx, frag_info in FRAGMENTS.items():
            valid_actions.append((target_idx, frag_idx))
    
    return valid_actions

def execute_action(smi, action: tuple[int, int]) -> tuple[Chem.Mol, str]:
    """
    执行动作：在指定位置嫁接指定片段。
    """
    mol = Chem.MolFromSmiles(smi)
    target_idx, frag_type_idx = action
    frag_info = FRAGMENTS[frag_type_idx]
    
    frag_smiles = frag_info['smiles']
    frag_attach_idx = frag_info['attach_idx']
    
    frag_mol = Chem.MolFromSmiles(frag_smiles)
    mol_size = mol.GetNumAtoms()
    combo = Chem.CombineMols(mol, frag_mol)
    
    editable_combo = Chem.EditableMol(combo)
    
    new_frag_attach_global_idx = mol_size + frag_attach_idx

    editable_combo.AddBond(target_idx, new_frag_attach_global_idx, BondType.SINGLE)
        
    new_mol = editable_combo.GetMol()

    try:
        SanitizeMol(new_mol, sanitizeOps=SanitizeFlags.SANITIZE_ALL)
    except Exception:
        # 如果无法 Sanitized，视为无效分子
        return None, None
        
    new_mol_noH = Chem.RemoveHs(new_mol, sanitize=False)
    smi = Chem.MolToSmiles(new_mol_noH)

    return new_mol_noH, smi

# --------------------------
# Molecular Data Processing (20D Atom Features, 2D Bond Features)
# --------------------------
def smiles_to_pyg_data(smiles: str, device: torch.device) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    # Atom features: 20D
    atom_features = [atom_features_enhanced(atom) for atom in mol.GetAtoms()]

    # Bond features: 2D (Bond Type, Polarity)
    electronegativity = {1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44}
    edge_index = []
    edge_attr = []
    
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        # 1. Bond Type (1, 2, 3 for S, D, T)
        bond_type = {
            BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3
        }.get(bond.GetBondType(), 1)
        
        # 2. Bond Polarity (Electronegativity difference)
        en_i = electronegativity.get(mol.GetAtomWithIdx(i).GetAtomicNum(), 0.0)
        en_j = electronegativity.get(mol.GetAtomWithIdx(j).GetAtomicNum(), 0.0)
        bond_polarity = abs(en_i - en_j)
        
        # 双向添加边和特征
        edge_index.extend([[i, j], [j, i]])
        edge_attr.extend([[bond_type, bond_polarity], [bond_type, bond_polarity]])

    if len(edge_index) == 0:
        # 处理只有单个原子的情况 (例如起始的甲烷)
        num_atoms = len(atom_features)
        for i in range(num_atoms):
            edge_index.append([i, i])
            edge_attr.append([1, 0.0]) # 自环，单键，极性为 0

    x = torch.tensor(atom_features, dtype=torch.float32, device=device)
    # edge_index 的形状是 [2, Num_Edges]
    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    # edge_attr 的形状是 [Num_Edges, 2]
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32, device=device)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


# --------------------------
# GINEConv Policy-Value Network (UPDATED to GINEConv)
# --------------------------
class AlphaZeroMolGCN(torch.nn.Module):
    """
    图卷积网络，已升级为 GINEConv 以利用 edge_attr (键特征)。
    """
    def __init__(self, input_dim: int = 20, hidden_dim: int = 128, num_layers: int = 5, edge_dim: int = 2):
        super().__init__()
        self.edge_dim = edge_dim
        self.convs = torch.nn.ModuleList()

        for i in range(num_layers):
            # GINEConv 需要一个内部的 MLP 来进行特征转换
            nn_mlp = torch.nn.Sequential(
                torch.nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            )
            # 使用 GINEConv 并传入 edge_dim
            self.convs.append(GINEConv(nn_mlp, edge_dim=self.edge_dim))

        self.relu = torch.nn.ReLU()

        # Policy Head 
        self.policy_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, NUM_FRAGMENTS) 
        )

        # Value Head
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
            torch.nn.Tanh()
        )

    def forward(self, batch: Batch) -> tuple[list[torch.Tensor], torch.Tensor]:
        # 关键修改：提取 edge_attr
        x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr

        for conv in self.convs:
            # 关键修改：将 edge_attr 传入 GINEConv
            x = conv(x, edge_index, edge_attr)
            x = self.relu(x)

        # Policy prediction
        P = self.policy_head(x) 
        
        P_split = []
        for i in range(batch.num_graphs):
            mask = (batch.batch == i)
            P_split.append(P[mask])

        global_feat = global_add_pool(x, batch.batch)
        V = self.value_head(global_feat)

        return P_split, V

# --------------------------
# MCTS Searcher (Unchanged)
# --------------------------
class MCTS:
    def __init__(self, nnet: torch.nn.Module, args: dict, device: torch.device):
        self.nnet = nnet
        self.args = args
        self.device = device

        self.Qsa = {}; self.Nsa = {}; self.Ns = {}; self.ProbDistr = {}; self.Vs = {}
        self.mol_cache = {}
        self.EPS = 1e-8

    def reset(self):
        self.Qsa.clear(); self.Nsa.clear(); self.Ns.clear(); self.ProbDistr.clear(); self.Vs.clear(); self.mol_cache.clear()

    def get_action_prob(self, mol, step, temp):
        s = Chem.MolToSmiles(mol)
        self.mol_cache[s] = mol

        for _ in range(self.args["numMCTSSims"]):
            self.search(s)

        valid_actions = self.Vs[s]
        counts = [self.Nsa.get((s, a), 0) for a in valid_actions]

        if temp == 0:
            max_cnt = max(counts) if counts else 0
            probs = [1.0 if c == max_cnt else 0.0 for c in counts]
            s_probs = sum(probs)
            if s_probs > 0: probs = [p/s_probs for p in probs]
        else:
            counts = [c ** (1.0 / temp) for c in counts]
            total = sum(counts)
            if total > 0:
                probs = [c / total for c in counts]
            else:
                probs = [1.0/len(counts) for _ in counts] if counts else []
            
        return probs, valid_actions

    def search(self, s) -> float:
        mol = Chem.MolFromSmiles(s)
        self.mol_cache[s] = mol

        if s not in self.Vs:
            valid_actions = get_valid_actions(s)
            if len(valid_actions) != 0:
                self.Vs[s] = valid_actions
            else:
                return -calculate_aggregated_reward(mol, self.args) 


        # Leaf node expansion
        if s not in self.ProbDistr:
            data = smiles_to_pyg_data(s, self.device)
            if data is None: return 0.0 # Sanity check for data creation
            
            with torch.no_grad():
                P_split, V = self.nnet(Batch.from_data_list([data]))

            P_raw = P_split[0].cpu().numpy() 
            
            valid_actions = self.Vs[s]
            
            # --- Apply Penalties ---
            mol_counts = count_fragment_types(mol)
            total_O_groups = mol_counts['Ether'] + mol_counts['Ester']

            probs_logits = []
            for (atom_idx, frag_type_idx) in valid_actions:
                logit = P_raw[atom_idx, frag_type_idx]
                frag_name = FRAGMENTS[frag_type_idx]['name']

                if frag_name in ['Ether', 'C_Ester', 'O_Ester', 'p1', 'p2', 'p3', 'p4', 'p5']:
                    logit = logit - PENALTY_STRENGTH_K * total_O_groups ** 2

                probs_logits.append(logit)
            
            probs_logits = np.array(probs_logits)
            
            # Softmax over valid actions
            if len(probs_logits) > 0:
                probs = np.exp(probs_logits - np.max(probs_logits))
                probs = probs / (np.sum(probs) + self.EPS)
                
                # Dirichlet Noise (Unchanged)
                epsilon = 0.2
                alpha = 0.2
                noise = np.random.dirichlet([alpha] * len(probs))
                probs = (1 - epsilon) * probs + epsilon * noise
            else:
                probs = []
            
            self.ProbDistr[s] = probs
            self.Ns[s] = 0
            return V.item()

        # UCT Selection
        valid_actions = self.Vs[s]
        cur_best = -float("inf")
        best_action = None

        for idx, a in enumerate(valid_actions):
            p = self.ProbDistr[s][idx]
            
            if (s, a) in self.Qsa:
                q = self.Qsa[(s, a)]
                nsa = self.Nsa[(s, a)]
                uct = q + self.args["cpuct"] * p * math.sqrt(self.Ns[s]) / (1 + nsa)
            else:
                uct = self.args["cpuct"] * p * math.sqrt(self.Ns[s] + self.EPS)

            if uct > cur_best:
                cur_best = uct
                best_action = a
        
        # Explore
        next_mol, next_smi = execute_action(s, best_action)
        if next_mol is None:
            v = -1.0 # Penalize invalid action
        else:
            v = self.search(next_smi)

        # Backprop
        if (s, best_action) in self.Qsa:
            nsa = self.Nsa[(s, best_action)]
            self.Qsa[(s, best_action)] = (nsa * self.Qsa[(s, best_action)] + v) / (nsa + 1)
            self.Nsa[(s, best_action)] += 1
        else:
            self.Qsa[(s, best_action)] = v
            self.Nsa[(s, best_action)] = 1

        self.Ns[s] += 1
        return v

# --------------------------
# Self-play and Training (Unchanged)
# --------------------------
def self_play(mcts: MCTS, args: dict, device: torch.device, file_handle, epoch: int) -> list:
    experience = []
    mol = init_methane()
    step = 0
    
    current_smiles = Chem.MolToSmiles(mol)
    while step < args["max_steps"]:
        mcts.reset()
        
        probs, valid_actions = mcts.get_action_prob(mol, step, args['temp'])
        
        if not valid_actions:
            break
            
        try:
            data = smiles_to_pyg_data(current_smiles, device)
        except ValueError:
            break

        # 构建 Policy Target
        num_atoms = data.x.shape[0]
        pi = torch.zeros((num_atoms, NUM_FRAGMENTS), dtype=torch.float32, device=device)
        
        for prob, action in zip(probs, valid_actions):
            atom_idx, frag_idx = action
            if atom_idx < num_atoms:
                pi[atom_idx, frag_idx] = prob
        
        pi_flat = pi.view(-1)
        
        experience.append((data, pi_flat))

        action_idx = np.random.choice(len(valid_actions), p=probs)
        mol, current_smiles = execute_action(current_smiles, valid_actions[action_idx])
        
        if mol is None:
             break

        step += 1

    current_smiles = Chem.MolToSmiles(mol)

    # 1. MCTS/RL 训练使用的标量奖励 Z (聚合奖励)
    final_aggregated_reward = calculate_aggregated_reward(mol, args)
    z = torch.tensor([final_aggregated_reward], dtype=torch.float32, device=device)

    # 2. 获取真实的多目标值 (用于 Pareto 分析)
    final_logp, final_qed = calculate_multi_objective_values(mol)

    # 3. 文件写入：记录 epoch, SMILES, 聚合奖励, LogP, QED
    file_handle.write(f"{epoch} {current_smiles} {final_aggregated_reward:.4f} {final_logp:.4f} {final_qed:.4f}\n")
    file_handle.flush()

    # append z to all inter state

    return [(v[0], v[1], z) for v in experience], current_smiles


def train_nnet(nnet, experience, args, optimizer, device):
    nnet.train()
    total_loss = 0.0
    random.shuffle(experience)
    batch_size = args["batch_size"]
    num_batches = len(experience) // batch_size

    if num_batches == 0: return 0.0

    for batch_idx in range(num_batches):
        batch_exp = experience[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        datas, pis, zs = zip(*batch_exp)

        batch = Batch.from_data_list(datas)
        
        batch_pi = torch.cat(pis, dim=0) 
        batch_z = torch.cat(zs, dim=0)

        optimizer.zero_grad()
        
        # Forward
        P_split, V = nnet(batch)
        batch_P = torch.cat(P_split, dim=0)
        
        batch_P_flat = batch_P.view(-1)
        
        loss_pi = 0
        idx_counter = 0
        
        for p_tensor in P_split:
            n_atoms = p_tensor.shape[0]
            n_dim = n_atoms * NUM_FRAGMENTS
            
            target_pi = batch_pi[idx_counter : idx_counter + n_dim]
            idx_counter += n_dim
            
            pred_flat = p_tensor.view(-1)
            
            log_pred = F.log_softmax(pred_flat, dim=0)
            
            loss_pi += -torch.sum(target_pi * log_pred)
            
        loss_pi /= len(P_split)

        loss_v = F.mse_loss(V.squeeze(), batch_z)
        total_loss_batch = loss_pi + args["value_weight"] * loss_v

        total_loss += total_loss_batch.item()
        
        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(nnet.parameters(), args["grad_clip"])
        optimizer.step()

    avg_loss = total_loss / num_batches
    log.info(f"Training completed: Batches={num_batches}, Average loss={avg_loss:.4f}")

    nnet.eval()

    return avg_loss

# --------------------------
# Main
# --------------------------
def main(args):
    device = torch.device(f"cuda:{args['gpu_id']}" if torch.cuda.is_available() and args['gpu_id'] >= 0 else "cpu")
    
    # 关键修改：将 edge_dim 传入网络初始化
    nnet = AlphaZeroMolGCN(
        args['input_dim'], 
        args['hidden_dim'], 
        args['num_layers'],
        args['edge_dim'] 
    ).to(device)
    
    nnet.eval()
    optimizer = torch.optim.Adam(nnet.parameters(), lr=args['lr'], weight_decay=args['weight_decay'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args['lr_step'], gamma=0.5)
    mcts = MCTS(nnet, args, device)
    experience_pool = deque(maxlen=args['exp_pool_size'])


    # 定义阶段边界
    # 假设总 num_epochs = 90
    phase_1_end = args['num_epochs'] // 3
    phase_2_end = 2 * args['num_epochs'] // 3
    for epoch in range(args['num_epochs']):
        curr_epoch = epoch + 1

        # ----------------------------------------------------
        # 动态更新权重 W: 实现分批次探索
        # ----------------------------------------------------
        if curr_epoch <= phase_1_end:
            # 阶段 I: 高 LogP (0.8, 0.2)
            args['logp_weight'] = 0.8
            args['qed_weight'] = 0.2
            phase_name = "I (High LogP)"
        elif curr_epoch <= phase_2_end:
            # 阶段 II: 折衷区域 (0.5, 0.5)
            args['logp_weight'] = 0.5
            args['qed_weight'] = 0.5
            phase_name = "II (Balanced)"
        else:
            # 阶段 III: 高 QED (0.2, 0.8)
            args['logp_weight'] = 0.2
            args['qed_weight'] = 0.8
            phase_name = "III (High QED)"

        log.info(f"Epoch {curr_epoch}/{args['num_epochs']} | Phase: {phase_name} | Weights: ({args['logp_weight']:.1f}, {args['qed_weight']:.1f})")
        # ----------------------------------------------------


        # log.info(f"Epoch {curr_epoch}/{args['num_epochs']}")
        
        # Self-play
        for _ in range(args['num_self_play']):
            exp, final_smiles = self_play(mcts, args, device, ff, curr_epoch)
            experience_pool.extend(exp)
            log.info(f"    {_:2d}/{args['num_self_play']} :: {final_smiles}")
            
        # Train
        train_nnet(nnet, list(experience_pool), args, optimizer, device)
        scheduler.step()
        

if __name__ == "__main__":
    ff = open('generated_molecules.smiles', 'w')
    log = build_log()
    
    config = {
        "gpu_id": 0,
        "max_steps": 12,
        "numMCTSSims": 50,
        "cpuct": 1.0,
        "temp": 1.0,
        "input_dim": 20, 
        "edge_dim": 2, 
        "hidden_dim": 128,
        "num_layers": 5,
        "lr": 0.001,
        "weight_decay": 1e-4,
        "lr_step": 20,
        "batch_size": 32,
        "value_weight": 1.0,
        "grad_clip": 1.0,
        "num_epochs": 30,
        "num_self_play": 50,
        "exp_pool_size": 1200,

        "logp_weight": 0.5,
        "qed_weight": 0.5,
    }
    
    main(config)
    ff.close()
