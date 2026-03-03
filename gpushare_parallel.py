import torch
import numpy as np
import math
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.multiprocessing as mp
import copy
from torch.multiprocessing import Queue, Value, Process, Lock
import os
from queue import Empty,deque
import gc
import sys
from rdkit import Chem
from rdkit.Chem.rdchem import BondType
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_add_pool
from rdkit.Chem import Crippen, SanitizeMol, SanitizeFlags
from mordred import Calculator, descriptors
from mordred.descriptors import EState
import logging
from typing import List, Tuple, Dict, Optional
import time


def build_log():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(processName)s - %(message)s',
        handlers=[
            logging.FileHandler('training_log.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# ============== module variable for Processces use
ATOM_CONFIG = { 'C': {'num': 6, 'max_bonds': 4}, }

# build log
log = build_log()

CONFIG = {
    "max_steps": 9,
    "numMCTSSims": 300,
    "cpuct": 1.0,
    "temp": 1.0,

    "batch_size": 128,

    "input_dim": 5,
    "hidden_dim": 128,
    "num_layers": 6,

    "value_weight": 0.5,
    "grad_clip": 1.0,
    "num_epochs": 200,
    "num_workers": 10,
    "nmols_epoch": 300,
    "exp_pool_size":3000,
    "lr": 0.005,
    "lr_step": 20,   
    "model_save_path": "latest_model.pth",
}

def calculate_reward(mol, config):
    mol_h = Chem.AddHs(mol)
    calc = Calculator(EState)
    result = calc(mol).asdict()
    value = result['SsCH3']
    minv, maxv = 4.58, 25

    if value < minv:
        norm = 0.0
    elif value > maxv:
        norm = 1.0
    else:
        norm = (value - minv) / (maxv - minv)

    return 1 - norm

def init_methane():
    return Chem.MolFromSmiles("C")

def get_valid_actions(mol: Chem.Mol, allowed_atoms: list = ['C']) -> list[tuple[int, str]]:
    valid_actions = []
    for atom in mol.GetAtoms():
        target_idx = atom.GetIdx()
        target_symbol = atom.GetSymbol()
        target_config = ATOM_CONFIG.get(target_symbol, {'max_bonds': 4})
        current_bonds = atom.GetDegree()
        if current_bonds >= target_config['max_bonds']:
            continue
        for add_symbol in allowed_atoms:
            skip = False
            if target_symbol == 'O' and add_symbol == 'O':
                skip = True
            if target_symbol == 'C' and add_symbol == 'O':
                if any(neigh.GetSymbol() == 'O' for neigh in atom.GetNeighbors()):
                    skip = True
            if not skip:
                valid_actions.append((target_idx, add_symbol))
    return valid_actions

def execute_action(mol: Chem.Mol, action: tuple[int, str]) -> Chem.Mol:
    target_idx, add_symbol = action
    add_config = ATOM_CONFIG[add_symbol]
    editable_mol = Chem.EditableMol(mol)
    new_atom = Chem.Atom(add_config['num'])
    new_idx = editable_mol.AddAtom(new_atom)
    try:
        editable_mol.AddBond(target_idx, new_idx, BondType.SINGLE)
    except Exception as e:
        target_symbol = mol.GetAtomWithIdx(target_idx).GetSymbol()
        raise ValueError(f"Bond formation failed ({target_symbol}-{add_symbol}): {str(e)}")
    new_mol = editable_mol.GetMol()
    try:
        SanitizeMol(new_mol, sanitizeOps=SanitizeFlags.SANITIZE_ALL)
    except Exception as e:
        raise ValueError(f"Invalid molecular structure: {str(e)}")
    return Chem.RemoveHs(new_mol, sanitize=False)


# -------------------------- 数据处理与模型定义（完全保留原始逻辑） --------------------------
def smiles_to_pyg_data(smiles: str, device: torch.device) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    electronegativity = {1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44}
    atom_features = []
    for atom in mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        valence_e = atom.GetTotalValence()
        degree = atom.GetDegree()
        max_bonds = {1: 1, 6: 4, 7: 3, 8: 2}.get(atomic_num, 1)
        en = electronegativity.get(atomic_num, 0.0)
        atom_features.append([atomic_num, valence_e, degree, max_bonds, en])

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = {
            BondType.SINGLE: 1,
            BondType.DOUBLE: 2,
            BondType.TRIPLE: 3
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

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        smiles=smiles
    )

class MCTS:
    def __init__(self, nnet: torch.nn.Module, args: dict, device: torch.device):
        self.nnet = nnet
        self.args = args
        self.device = device
        self.Qsa = {}
        self.Nsa = {}
        self.Ns = {}
        self.ProbDistr = {}
        self.Es = {}
        self.Vs = {}
        self.mol_cache = {}
        self.EPS = 1e-8

    def reset(self):
        self.Qsa.clear()
        self.Nsa.clear()
        self.Ns.clear()
        self.ProbDistr.clear()
        self.Es.clear()
        self.Vs.clear()
        self.mol_cache.clear()

    def get_action_prob(self, mol: Chem.Mol, step: int, temp: float = 1.0, current_epoch: int = 0) -> tuple[list[float], list[tuple[int, str]]]:
        s = Chem.MolToSmiles(mol)
        self.mol_cache[s] = mol
        if s not in self.Vs:
            self.Vs[s] = get_valid_actions(mol)
        if step >= self.args["max_steps"]:
            self.Es[s] = calculate_reward(mol, self.args)
        else:
            self.Es[s] = -1.0 if len(self.Vs[s]) == 0 else 0.0

        for _ in range(self.args["numMCTSSims"]):
            self.search(mol, step, copy_mol=True)

        valid_actions = self.Vs[s]
        counts = [self.Nsa.get((s, a), 0) for a in valid_actions]

        if temp == 0:
            max_cnt = max(counts)
            probs = [1.0 if c == max_cnt else 0.0 for c in counts]
        else:
            use_temp = 1 - current_epoch / self.args['num_epochs']
            counts = [c ** (use_temp / temp) for c in counts]
            total = sum(counts)
            probs = [c / total for c in counts]
        return probs, valid_actions

    def search(self, mol: Chem.Mol, step: int, copy_mol: bool = False) -> float:
        s = Chem.MolToSmiles(mol)
        mol = Chem.Mol(mol)
        self.mol_cache[s] = mol

        if s not in self.Es:
            if step >= self.args["max_steps"]:
                self.Es[s] = calculate_reward(mol, self.args)
            else:
                self.Vs[s] = get_valid_actions(mol)
                self.Es[s] = -1 if len(self.Vs[s]) == 0 else calculate_reward(mol, self.args)

        if self.Es[s] != 0:
            return -self.Es[s]
        
        if s not in self.ProbDistr:
            data = smiles_to_pyg_data(s, self.device)
            data.batch = torch.tensor([0], dtype=torch.long, device=self.device)

            self.nnet.eval()
            with torch.no_grad():
                P_split, V = self.nnet(Batch.from_data_list([data]))
            self.nnet.train()

            if s not in self.Vs:
                log.error(f"Smile not in Vs: {s}")
                return 0.0
            valid_actions = self.Vs[s]

            heavy_indices = [a[0] for a in valid_actions]
            P_atom = P_split[0].cpu().numpy()

            P_action = []
            for hid in heavy_indices:
                if 0 <= hid < len(P_atom):
                    P_action.append(P_atom[hid])
                else:
                    P_action.append(-float("inf"))
            P_action = np.array(P_action)
            if np.all(P_action == -float("inf")):
                P_action = np.ones_like(P_action) / len(P_action)
            else:
                P_action = np.exp(P_action - np.max(P_action))
                P_action = P_action / np.sum(P_action)

            self.ProbDistr[s] = P_action
            self.Ns[s] = 0
            return -V.item()

        valid_actions = self.Vs[s]
        cur_best = -float("inf")
        best_action = None

        for idx, a in enumerate(valid_actions):
            if (s, a) in self.Qsa:
                q = self.Qsa[(s, a)]
                p = self.ProbDistr[s][idx]
                nsa = self.Nsa[(s, a)]
                uct = q + self.args["cpuct"] * p * math.sqrt(self.Ns[s]) / (1 + nsa)
            else:
                p = self.ProbDistr[s][idx]
                uct = self.args["cpuct"] * p * math.sqrt(self.Ns[s] + self.EPS)

            if uct > cur_best:
                cur_best = uct
                best_action = a
        
        if best_action is None:
            return 0.0
        next_mol = execute_action(mol, best_action)
        v = self.search(next_mol, step + 1, copy_mol=True)

        if (s, best_action) in self.Qsa:
            nsa = self.Nsa[(s, best_action)]
            self.Qsa[(s, best_action)] = (nsa * self.Qsa[(s, best_action)] + v) / (nsa + 1)
            self.Nsa[(s, best_action)] += 1
        else:
            self.Qsa[(s, best_action)] = v
            self.Nsa[(s, best_action)] = 1

        self.Ns[s] += 1
        return -v

class AlphaZeroMolGCN(torch.nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 128, num_layers: int = 8):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.relu = torch.nn.ReLU()
        self.policy_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1)
        )
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
            torch.nn.Tanh()
        )

    def forward(self, batch: Batch) -> tuple[list[torch.Tensor], torch.Tensor]:
        x, edge_index = batch.x, batch.edge_index
        for conv in self.convs:
            x = conv(x, edge_index)
            x = self.relu(x)
        P = self.policy_head(x).squeeze(-1)
        P_split = []
        for i in range(batch.num_graphs):
            mask = (batch.batch == i)
            P_split.append(P[mask])
        global_feat = global_add_pool(x, batch.batch)
        V = self.value_head(global_feat)
        return P_split, V

# -------------------------- 进程函数 --------------------------
def worker_process(
    worker_id: int,
    total_mol_count: Value,
    total_put_count: Value,
    stop_flag: Value,
    exp_queue: Queue,  
    args: dict
):
    gpu_id = worker_id % torch.cuda.device_count() if torch.cuda.is_available() else -1
    # device = torch.device(f"cuda:{gpu_id}" if gpu_id != -1 and torch.cuda.is_available() else "cpu")
    device = torch.device("cuda:0")
    log.info(f"Worker {worker_id} initialized with device: {device}")

    # load newest model from main process 
    nnet = AlphaZeroMolGCN(
        input_dim=CONFIG["input_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"]
    ).to(device)

    state_dict = torch.load(args["model_save_path"], map_location=device)
    nnet.load_state_dict(state_dict)
    nnet.eval()

    log.info(f"Worker {worker_id} loaded latest model")
    mcts = MCTS(nnet, args, device)

    local_exp = []
    local_smi_reward = []

    while True:
        #  generate one mol
        mol_exp, smiles, reward = generate_one_mol(mcts, args, device, worker_id)
        local_exp.extend(mol_exp)
        local_smi_reward.append((smiles, reward))

        # log.info(f"Worker {worker_id} generated molecule: {smiles}, reward={reward:.4f}")

        # count mols num (global) with lock
        with total_mol_count.get_lock():
            total_mol_count.value += 1
            current_total = total_mol_count.value

            if current_total >= CONFIG["nmols_epoch"]:
                stop_flag.value = True
                break

    # send exp to main process
    exp_queue.put((worker_id, local_smi_reward, local_exp))
    log.info(f"Worker {worker_id} sending {len(local_exp)} experiences")

    torch.cuda.empty_cache()
    del nnet 
    del mcts 
    del local_exp 
    del local_smi_reward
    gc.collect()  # 强制垃圾回收



def generate_one_mol(mcts: MCTS, args: dict, device: torch.device, worker_id: int) -> Tuple[list, str, float]:
    """生成一个分子，返回经验、SMILES、奖励（完全保留原始逻辑）"""
    mol = init_methane()
    step = 0
    mol_exp = []
    while step < args["max_steps"]:
        mcts.reset()
        probs, valid_actions = mcts.get_action_prob(mol, step, temp=args["temp"])
        if not valid_actions:
            # log.warning(f"Worker {worker_id} no valid actions at step {step}, stopping molecule generation")
            break

        current_smiles = Chem.MolToSmiles(mol)
        data = smiles_to_pyg_data(current_smiles, device)
        pi = torch.zeros(data.x.shape[0], dtype=torch.float32, device=device)
        for prob, action in zip(probs, valid_actions):
            heavy_idx = action[0]
            if 0 <= heavy_idx < data.x.shape[0]:
                pi[heavy_idx] = prob

        # 执行动作生成下一个分子
        action_idx = np.random.choice(len(valid_actions), p=probs)
        mol = execute_action(mol, valid_actions[action_idx])
        step += 1

        # 计算奖励，经验存入本地内存（转CPU避免GPU张量序列化问题）
        reward = calculate_reward(mol, args)
        z = torch.tensor([reward], dtype=torch.float32)
        mol_exp.append((data.cpu(), pi.cpu(), z.cpu()))
    
    # log.info(f"Worker {worker_id} generate mol: {current_smiles}")

    final_smiles = Chem.MolToSmiles(mol)
    return mol_exp, final_smiles, reward

# -------------------------- 主进程逻辑（经验全程内存缓存，仅保存模型） --------------------------
def train_nnet(
    nnet: torch.nn.Module,
    total_experience: list,  # 内存经验列表
    args: dict,
    optimizer: torch.optim.Optimizer,
    device: torch.device
) -> float:

    """训练神经网络（完全保留原始逻辑）"""
    nnet.train()
    total_loss = 0.0
    np.random.shuffle(total_experience)
    batch_size = args["batch_size"]
    num_batches = len(total_experience) // batch_size

    if num_batches == 0:
        log.warning(f"Insufficient experience for training: only {len(total_experience)} samples")
        return 0.0

    for batch_idx in range(num_batches):
        batch_exp = total_experience[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        datas, pis, zs = zip(*batch_exp)

        # CPU→GPU批量转移（训练时才转移，节省内存）
        datas_gpu = [d.to(device) for d in datas]
        pis_gpu = torch.cat(pis).to(device)
        zs_gpu = torch.cat(zs).to(device)

        batch = Batch.from_data_list(datas_gpu)
        P_split, V = nnet(batch)
        batch_P = torch.cat(P_split, dim=0)

        # 计算损失
        policy_loss = torch.nn.functional.cross_entropy(batch_P, pis_gpu)
        value_loss = torch.nn.functional.mse_loss(V.squeeze(), zs_gpu)
        total_loss_batch = policy_loss + args["value_weight"] * value_loss

        # 反向传播优化
        optimizer.zero_grad()
        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(nnet.parameters(), args["grad_clip"])
        optimizer.step()

        total_loss += total_loss_batch.item()

    avg_loss = total_loss / num_batches
    log.info(f"Training completed: average loss = {avg_loss:.4f}")
    return avg_loss


def main():
    # 初始化多进程环境（torch推荐spawn，适配GPU）
    if mp.get_start_method(allow_none=True) != 'spawn':
         mp.set_start_method('spawn', force=True)

    manager = mp.Manager()

    log.info(f"Multiprocessing start method: {mp.get_start_method()}")



    # 主进程训练设备
    main_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log.info(f"Main process training device: {main_device}")
    log.info(f"Available GPUs: {torch.cuda.device_count()}")

    # 初始化主模型和优化器
    main_nnet = AlphaZeroMolGCN(
        input_dim=CONFIG["input_dim"],
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"]
    ).to(main_device)
    torch.save(main_nnet.state_dict(), CONFIG["model_save_path"])
    log.info(f"Initial model saved to {CONFIG['model_save_path']}")

    optimizer = torch.optim.Adam(main_nnet.parameters(), lr=CONFIG["lr"])

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=CONFIG["lr_step"],
        gamma=0.5
    )

    # open file for smi and reward, save each epoch
    ofile_smi_reward = open('generated_mols.txt', 'w')

    # make exprience queue
    experience_pool = deque(maxlen=CONFIG["exp_pool_size"])

    # 训练循环（每个epoch：生成分子→收集经验→训练→保存最新模型）
    for epoch in range(CONFIG["num_epochs"]):
        log.info("="*60)
        log.info(f"Starting epoch {epoch + 1}/{CONFIG['num_epochs']}")
        log.info("="*60)

        # 初始化共享变量和经验队列（每个epoch重置）
        total_mol_count = Value('i', 0)  # 全局分子计数（共享内存）
        total_put_count = Value('i', 0)  # 全局分子计数（共享内存）
        stop_flag = Value('b', False)    # 停止生成标志（共享内存）
        exp_queue = manager.Queue()              # 经验传输队列（仅内存）
        processes = []

        # start n processes 
        for worker_id in range(1, CONFIG["num_workers"] + 1):
            p = Process(
                target=worker_process,
                args=(worker_id, total_mol_count, total_put_count, stop_flag, exp_queue, CONFIG),
                name=f"Worker-{worker_id}"
            )
            p.start()
            processes.append(p)
            log.info(f"Started Worker {worker_id} (PID: {p.pid})")

        # check total mols generated
        while True:
            with total_mol_count.get_lock():
                current_total = total_mol_count.value

            if current_total >= CONFIG["nmols_epoch"]:
                stop_flag.value = True
                log.info(f"Target molecule count reached: {current_total}/{CONFIG['nmols_epoch']}")
                break
            time.sleep(0.5)  # 短轮询，避免CPU占用过高

        # synchronize all processces 
        for idx, p in enumerate(processes):
            p.join()
            log.info(f"-- ChildProcess Worker {idx} exit")
        time.sleep(1)

        # check send exp done
        queue_size = exp_queue.qsize()
        log.info(f"=== Got {queue_size} Process Data")
        time.sleep(0.5)

        # -------------------------- collect exp --------------------------
        received_smi_reward = []
        log.info(f"=== MainProcess | Receive Worker data ...")
        while True:
            try:
                worker_id, smi_reward_data, exp_data = exp_queue.get_nowait()
                experience_pool.extend(exp_data)
                received_smi_reward.extend(smi_reward_data)
                log.info(f"   Queue: Receive {len(exp_data)} experiences from Process {worker_id}")
            except Empty:
                log.info(f"=== Queue is Empty Now")
                break

        # save generated smi and reward to file
        for mol in received_smi_reward:
            smi, reward = mol
            ofile_smi_reward.write(f"{epoch} {smi} {reward}\n")
            ofile_smi_reward.flush()
        log.info('generated mols in epoch-{epoch} has been writed to file')

        # -------------------------- train and save model --------------------------
        log.info(f"Collected experience pool size: {len(experience_pool)}")
        avg_loss = train_nnet(main_nnet, list(experience_pool), CONFIG, optimizer, main_device)
        scheduler.step()

        # save newest model 
        torch.save(main_nnet.state_dict(), CONFIG["model_save_path"])
        log.info(f"Epoch {epoch + 1} - Latest model saved to {CONFIG['model_save_path']}")

        torch.cuda.empty_cache()
        del exp_queue
        gc.collect()


if __name__ == "__main__":
    main()
