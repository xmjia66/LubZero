import torch
import numpy as np
import math
from collections import deque
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from torch_geometric.data import Data, Batch 
from torch_geometric.nn import GCNConv, global_add_pool, GINEConv 
import torch.nn.functional as F
from rdkit.Chem import Crippen, SanitizeMol, SanitizeFlags, QED
from mordred import Calculator, descriptors
import logging
import random

FRAGMENTS = {
    0: {'name': 'C',       'smiles': 'C',        'attach_idx': 0},
    1: {'name': 'Ether',   'smiles': 'COC',        'attach_idx': 0},
    2: {'name': 'C_Ester', 'smiles': 'CC(=O)OC',   'attach_idx': 0},
    3: {'name': 'O_Ester', 'smiles': 'CC(=O)OC',   'attach_idx': 4},
    4: {'name': 'ph',   'smiles': 'c1ccccc1',   'attach_idx': 0},
    5: {'name': 'C6',   'smiles': 'C1CCCCC1',   'attach_idx': 0},
}

NUM_FRAGMENTS = len(FRAGMENTS)

PENALTY_STRENGTH_K = 0.0

def count_fragment_types(mol: Chem.Mol) -> dict:
    if mol is None:
        return {'Ether': 0, 'Ester': 0}

    ester_matches = mol.GetSubstructMatches(Chem.MolFromSmarts('C(=O)O'))
    num_ester = len(ester_matches)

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

ATOM_CONFIG = { 
    'C': {'num': 6, 'max_bonds': 4},
    'O': {'num': 8, 'max_bonds': 2},
}

def one_hot_encoding(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1] 
    return [x == s for s in allowable_set]

def atom_features_enhanced(atom: Chem.Atom) -> list:
    features = one_hot_encoding(atom.GetSymbol(), ['C', 'N', 'O', 'F', 'Other']) 
    features += one_hot_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5]) 
    features += one_hot_encoding(atom.GetFormalCharge(), [-1, 0, 1]) 
    features.append(atom.GetIsAromatic())
    features += one_hot_encoding(atom.GetImplicitValence(), [0, 1, 2, 3]) 
    features.append(atom.IsInRing())
    return [float(f) for f in features] 

def normalize_value(value, minv, maxv):
    if value < minv:
        return 0.0
    elif value > maxv:
        return 1.0
    else:
        return (value - minv) / (maxv - minv)

def calculate_logP_norm(mol):
    try:
        value = Crippen.MolLogP(mol)
    except Exception:
        return 0.0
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
    return calculate_logP_target(mol)

def calculate_QED_target(mol):
    if mol is None:
        return 0.0
    else:
        value =  QED.qed(mol)
        target = 0.8
        return 1 - abs(target - value) 

def calculate_aggregated_reward(mol, config):
    if mol is None:
        return 0.0

    norm_logp = calculate_logP_target(mol)
    norm_qed = calculate_QED_target(mol)

    w_logp = config.get("logp_weight", 0.5)
    w_qed = config.get("qed_weight", 0.5)

    return w_logp * norm_logp + w_qed * norm_qed

def calculate_multi_objective_values(mol):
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
    return Chem.MolFromSmiles("C")

def get_valid_actions(smi) -> list[tuple[int, int]]:
    valid_actions = []
    mol = Chem.MolFromSmiles(smi)
    
    for atom in mol.GetAtoms():
        target_idx = atom.GetIdx()
        
        current_bonds = atom.GetExplicitValence() 
        if current_bonds >= atom.GetTotalValence():
            continue
        
        for frag_idx, frag_info in FRAGMENTS.items():
            valid_actions.append((target_idx, frag_idx))
    
    return valid_actions

def execute_action(smi, action: tuple[int, int]) -> tuple[Chem.Mol, str]:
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
        return None, None
        
    new_mol_noH = Chem.RemoveHs(new_mol, sanitize=False)
    smi = Chem.MolToSmiles(new_mol_noH)

    return new_mol_noH, smi

def smiles_to_pyg_data(smiles: str, device: torch.device) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    atom_features = [atom_features_enhanced(atom) for atom in mol.GetAtoms()]

    electronegativity = {1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44}
    edge_index = []
    edge_attr = []
    
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        
        bond_type = {
            BondType.SINGLE: 1, BondType.DOUBLE: 2, BondType.TRIPLE: 3
        }.get(bond.GetBondType(), 1)
        
        en_i = electronegativity.get(mol.GetAtomWithIdx(i).GetAtomicNum(), 0.0)
        en_j = electronegativity.get(mol.GetAtomWithIdx(j).GetAtomicNum(), 0.0)
        bond_polarity = abs(en_i - en_j)
        
        edge_index.extend([[i, j], [j, i]])
        edge_attr.extend([[bond_type, bond_polarity], [bond_type, bond_polarity]])

    if len(edge_index) == 0:
        num_atoms = len(atom_features)
        for i in range(num_atoms):
            edge_index.append([i, i])
            edge_attr.append([1, 0.0]) 

    x = torch.tensor(atom_features, dtype=torch.float32, device=device)
    edge_index = torch.tensor(edge_index, dtype=torch.long, device=device).t().contiguous()
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32, device=device)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)

class AlphaZeroMolGCN(torch.nn.Module):
    def __init__(self, input_dim: int = 20, hidden_dim: int = 128, num_layers: int = 5, edge_dim: int = 2):
        super().__init__()
        self.edge_dim = edge_dim
        self.convs = torch.nn.ModuleList()

        for i in range(num_layers):
            nn_mlp = torch.nn.Sequential(
                torch.nn.Linear(input_dim if i == 0 else hidden_dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINEConv(nn_mlp, edge_dim=self.edge_dim))

        self.relu = torch.nn.ReLU()

        self.policy_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, NUM_FRAGMENTS) 
        )

        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
            torch.nn.Tanh()
        )

    def forward(self, batch: Batch) -> tuple[list[torch.Tensor], torch.Tensor]:
        x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr

        for conv in self.convs:
            x = conv(x, edge_index, edge_attr)
            x = self.relu(x)

        P = self.policy_head(x) 
        
        P_split = []
        for i in range(batch.num_graphs):
            mask = (batch.batch == i)
            P_split.append(P[mask])

        global_feat = global_add_pool(x, batch.batch)
        V = self.value_head(global_feat)

        return P_split, V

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

        if s not in self.ProbDistr:
            data = smiles_to_pyg_data(s, self.device)
            if data is None: return 0.0 
            
            with torch.no_grad():
                P_split, V = self.nnet(Batch.from_data_list([data]))

            P_raw = P_split[0].cpu().numpy() 
            
            valid_actions = self.Vs[s]
            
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
            
            if len(probs_logits) > 0:
                probs = np.exp(probs_logits - np.max(probs_logits))
                probs = probs / (np.sum(probs) + self.EPS)
                
                epsilon = 0.2
                alpha = 0.2
                noise = np.random.dirichlet([alpha] * len(probs))
                probs = (1 - epsilon) * probs + epsilon * noise
            else:
                probs = []
            
            self.ProbDistr[s] = probs
            self.Ns[s] = 0
            return V.item()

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
        
        next_mol, next_smi = execute_action(s, best_action)
        if next_mol is None:
            v = -1.0 
        else:
            v = self.search(next_smi)

        if (s, best_action) in self.Qsa:
            nsa = self.Nsa[(s, best_action)]
            self.Qsa[(s, best_action)] = (nsa * self.Qsa[(s, best_action)] + v) / (nsa + 1)
            self.Nsa[(s, best_action)] += 1
        else:
            self.Qsa[(s, best_action)] = v
            self.Nsa[(s, best_action)] = 1

        self.Ns[s] += 1
        return v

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

    final_aggregated_reward = calculate_aggregated_reward(mol, args)
    z = torch.tensor([final_aggregated_reward], dtype=torch.float32, device=device)

    final_logp, final_qed = calculate_multi_objective_values(mol)

    file_handle.write(f"{epoch} {current_smiles} {final_aggregated_reward:.4f} {final_logp:.4f} {final_qed:.4f}\n")
    file_handle.flush()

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

def main(args):
    device = torch.device(f"cuda:{args['gpu_id']}" if torch.cuda.is_available() and args['gpu_id'] >= 0 else "cpu")
    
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

    phase_1_end = args['num_epochs'] // 3
    phase_2_end = 2 * args['num_epochs'] // 3
    for epoch in range(args['num_epochs']):
        curr_epoch = epoch + 1

        if curr_epoch <= phase_1_end:
            args['logp_weight'] = 0.8
            args['qed_weight'] = 0.2
            phase_name = "I (High LogP)"
        elif curr_epoch <= phase_2_end:
            args['logp_weight'] = 0.5
            args['qed_weight'] = 0.5
            phase_name = "II (Balanced)"
        else:
            args['logp_weight'] = 0.2
            args['qed_weight'] = 0.8
            phase_name = "III (High QED)"

        log.info(f"Epoch {curr_epoch}/{args['num_epochs']} | Phase: {phase_name} | Weights: ({args['logp_weight']:.1f}, {args['qed_weight']:.1f})")
        
        for _ in range(args['num_self_play']):
            exp, final_smiles = self_play(mcts, args, device, ff, curr_epoch)
            experience_pool.extend(exp)
            log.info(f"    {_:2d}/{args['num_self_play']} :: {final_smiles}")
            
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
