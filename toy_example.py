import torch
import numpy as np
import math
import logging
from collections import deque
from rdkit import Chem
from rdkit.Chem import Crippen, SanitizeMol, SanitizeFlags
from rdkit.Chem.rdchem import BondType
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, global_add_pool
from rdkit.Chem import Descriptors


def calculate_logp(mol: Chem.Mol) -> float:
    mol_no_h = Chem.RemoveHs(mol)
    return Crippen.MolLogP(mol_no_h)

def calculate_mw(mol: Chem.Mol) -> float:
    mol_no_h = Chem.RemoveHs(mol)
    return Descriptors.MolWt(mol_no_h)


def calculate_branching_degree(mol: Chem.Mol) -> int:
    return sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "C" and atom.GetDegree() >= 3)

def calculate_reward(mol: Chem.Mol, args) -> float:
    logp = calculate_logp(mol)
    min_logp = -0.5
    max_logp = 7.0
    
    if logp <= min_logp:
        norm_logp = 0.0
    elif logp >= max_logp:
        norm_logp = 1.0
    else:
        norm_logp = (logp - min_logp) / (max_logp - min_logp)
    
    branching = calculate_branching_degree(mol)
    min_branch = 0
    max_branch = 10
    
    if branching <= min_branch:
        norm_branch = 1.0
    elif branching >= max_branch:
        norm_branch = 0.0
    else:
        norm_branch = 1 - (branching - min_branch) / (max_branch - min_branch)
    
    branch_weight = getattr(args, 'branch_weight', 0.5)
    
    return logp_weight * norm_logp + branch_weight * norm_branch


def calculate_reward_logp(mol: Chem.Mol, args) -> float:
    logp = calculate_logp(mol)
    
    min_logp = -0.5
    max_logp = 7.0
    
    if logp <= min_logp:
        return 0.0
    if logp >= max_logp:
        return 1.0
    
    scaled_reward = (logp - min_logp) / (max_logp - min_logp)
    
    return scaled_reward


# Atom configuration: atomic number, max bonds, symbol
ATOM_CONFIG = {
    'C': {'num': 6, 'max_bonds': 4, 'symbol': 'C'},
    'O': {'num': 8, 'max_bonds': 2, 'symbol': 'O'}
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('train.log'), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

def smiles_to_pyg_data(smiles: str) -> Data:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    electronegativity = {1: 2.20, 6: 2.55, 7: 3.04, 8: 3.44}  # Electronegativity for H/C/N/O
    atom_features = []
    for atom in mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        valence_e = atom.GetTotalValence()
        degree = atom.GetDegree()
        max_bonds = {1: 1, 6: 4, 7: 3, 8: 2}.get(atomic_num, 1)  # Max bonds for common atoms
        en = electronegativity.get(atomic_num, 0.0)  # Set 0.0 for unknown atoms
        atom_features.append([atomic_num, valence_e, degree, max_bonds, en])

    # Bond features (2-dimensional): bond type (1=single, 2=double, 3=triple), bond polarity (electronegativity difference)
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        # Map bond type to numerical value
        bond_type = {
            BondType.SINGLE: 1,
            BondType.DOUBLE: 2,
            BondType.TRIPLE: 3
        }.get(bond.GetBondType(), 1)
        # Calculate bond polarity (absolute difference of electronegativity)
        en_i = electronegativity.get(mol.GetAtomWithIdx(i).GetAtomicNum(), 0.0)
        en_j = electronegativity.get(mol.GetAtomWithIdx(j).GetAtomicNum(), 0.0)
        bond_polarity = abs(en_i - en_j)
        
        # Add bidirectional edges for undirected graph
        edge_index.extend([[i, j], [j, i]])
        edge_attr.extend([[bond_type, bond_polarity], [bond_type, bond_polarity]])

    # Handle non-bond cases (e.g., single-atom molecules): add self-loops
    if len(edge_index) == 0:
        num_atoms = len(atom_features)
        for i in range(num_atoms):
            edge_index.extend([[i, i]])
            edge_attr.extend([[1, 0.0]])  # Treat self-loop as single bond with 0 polarity

    # Convert to PyTorch tensors
    x = torch.tensor(atom_features, dtype=torch.float32)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()  # Adapt to PyG format
    edge_attr = torch.tensor(edge_attr, dtype=torch.float32)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        smiles=smiles  # Save SMILES for later tracking
    )


def get_valid_actions(mol: Chem.Mol, allowed_atoms: list = ['C']) -> list[tuple[int, str]]:
    valid_actions = []
    
    for atom in mol.GetAtoms():
        target_idx = atom.GetIdx()
        target_symbol = atom.GetSymbol()
        target_config = ATOM_CONFIG.get(target_symbol, {'max_bonds': 4, 'num': atom.GetAtomicNum()})
        
        # Check if target atom has remaining bonding capacity
        current_bonds = atom.GetDegree()
        if current_bonds >= target_config['max_bonds']:
            log.debug(f"Skipping target atom idx={target_idx} ({target_symbol}): Bonding capacity exhausted ({current_bonds}/{target_config['max_bonds']})")
            continue
        
        # Generate actions for each allowed atom type
        for add_symbol in allowed_atoms:
            add_config = ATOM_CONFIG[add_symbol]
            # Chemical rules: 1. O does not bond with O; 2. Avoid unstable bonds (e.g., C-O-O)
            skip_flag = False
            if target_symbol == 'O' and add_symbol == 'O':
                log.debug(f"Skipping action ({target_idx}, {add_symbol}): O atoms do not bond with O")
                skip_flag = True
            # Avoid O bonding to C that already bonds with O (reduce peroxide risk)
            if target_symbol == 'C' and add_symbol == 'O':
                has_o_neighbor = any(neigh.GetSymbol() == 'O' for neigh in atom.GetNeighbors())
                if has_o_neighbor:
                    log.debug(f"Skipping action ({target_idx}, {add_symbol}): C atom already bonds with O (avoid C-O-O)")
                    skip_flag = True
            if not skip_flag:
                valid_actions.append((target_idx, add_symbol))
    
    log.debug(f"Executable actions for current molecule: {valid_actions}")
    return valid_actions


def execute_action(mol: Chem.Mol, action: tuple[int, str]) -> Chem.Mol:
    target_idx, add_symbol = action
    num_atoms = mol.GetNumAtoms()
    add_config = ATOM_CONFIG[add_symbol]
   
    # Add new atom and form bond
    editable_mol = Chem.EditableMol(mol)
    new_atom = Chem.Atom(add_config['num'])
    new_idx = editable_mol.AddAtom(new_atom)
    
    # Form single bond (consistent with stability of most organic molecules)
    try:
        editable_mol.AddBond(target_idx, new_idx, BondType.SINGLE)
    except Exception as e:
        target_symbol = mol.GetAtomWithIdx(target_idx).GetSymbol()
        raise ValueError(f"Bond formation failed ({target_idx}-{new_idx}, {target_symbol}-{add_symbol}): {str(e)}")
    
    # Chemical validation (strict mode)
    new_mol = editable_mol.GetMol()
    try:
        SanitizeMol(new_mol, sanitizeOps=SanitizeFlags.SANITIZE_ALL)
    except Exception as e:
        target_symbol = mol.GetAtomWithIdx(target_idx).GetSymbol()
        raise ValueError(
            f"Invalid molecular structure after adding {add_symbol} to {target_symbol} (idx={target_idx}): "
            f"{str(e)} (possible bonding conflict)"
        )
    
    # Maintain implicit hydrogen state
    new_mol = Chem.RemoveHs(new_mol, sanitize=False)
    return new_mol


def init_methane() -> Chem.Mol:
    """Initialize methane molecule with implicit hydrogen (starting point)"""
    mol = Chem.MolFromSmiles("C")  # Methane SMILES
    return mol


class MCTS:
    def __init__(self, nnet: torch.nn.Module, args: dict):
        """
        Initialize Monte Carlo Tree Searcher
        Args:
            nnet: Neural network for predicting policy (P) and value (V)
            args: Hyperparameter dictionary
        """
        self.nnet = nnet
        self.args = args
        self.reset()  # 初始化时调用重置方法

        # MCTS core caches
        self.Qsa = {}  # (s, action) → Action value (average reward)
        self.Nsa = {}  # (s, action) → Action visit count
        self.Ns = {}   # s → State visit count
        self.Ps = {}   # s → Action probability list
        self.Es = {}   # s → Terminal flag (1=win, -1=loss, 0=non-terminal)
        self.Vs = {}   # s → List of valid action tuples
        self.mol_cache = {}  # s → Molecule object cache

        self.EPS = 1e-8  # Prevent division by zero
    
    def reset(self):
        """重置所有MCTS缓存，确保每次搜索独立"""
        self.Qsa = {}
        self.Nsa = {}
        self.Ns = {}
        self.Ps = {}
        self.Es = {}
        self.Vs = {}
        self.mol_cache = {}
        self.EPS = 1e-8

    def get_action_prob(self, mol: Chem.Mol, step: int, temp: float = 1.0) -> tuple[list[float], list[tuple[int, str]]]:
        """
        Perform MCTS search and return action probability distribution
        Args:
            mol: Current molecule
            step: Current generation step
            temp: Temperature parameter (exploration-exploitation control)
        Returns:
            probs: Action probabilities
            valid_actions: List of valid actions
        """
        s = Chem.MolToSmiles(mol)
        self.mol_cache[s] = mol

        # Initialize valid actions if not cached
        if s not in self.Vs:
            self.Vs[s] = get_valid_actions(mol)

        # Determine terminal state
        if step >= self.args["max_steps"]:
            #logp = calculate_logp(mol)
            #self.Es[s] = 1 if logp > 2.0 else -1
            self.Es[s] = calculate_reward(mol, self.args)  # 这里调用奖励函数
        else:
            if len(self.Vs[s]) == 0:
                self.Es[s] = -1.0  # 无有效动作
            else:
                self.Es[s] = 0.0  # 继续生成

        # Perform MCTS simulations
        for _ in range(self.args["numMCTSSims"]):
            self.search(mol, step, copy_mol=True)
        log.info(f"MCTS Search Done: RootNode-SMILES={s}, Simulations={self.args['numMCTSSims']}")

        # Generate action probabilities
        valid_actions = self.Vs[s]
        if len(valid_actions) == 0:
            raise ValueError(f"No valid actions for state {s}")
        counts = [self.Nsa.get((s, a), 0) for a in valid_actions]
        log.info(f"valid actions: {valid_actions} {counts}")

        
        # Apply temperature
        if temp == 0:
            max_cnt = max(counts)
            probs = [1.0 if c == max_cnt else 0.0 for c in counts]
        else:
            counts = [c ** (1.0 / temp) for c in counts]
            total = sum(counts)
            probs = [c / total for c in counts]
            
        return probs, valid_actions

    def search(self, mol: Chem.Mol, step: int, copy_mol: bool = False) -> float:
        """
        Recursive MCTS search (UCT Selection → Expansion → Evaluation → Backpropagation)
        Args:
            mol: Current molecule
            step: Current step
            copy_mol: Whether to copy molecule to avoid modification
        Returns:
            float: State value from opponent's perspective
        """
        s = Chem.MolToSmiles(mol)
        if copy_mol:
            mol = Chem.Mol(mol)
        self.mol_cache[s] = mol

        # Check terminal state
        if s not in self.Es:
            if step >= self.args["max_steps"]:
                self.Es[s] = calculate_reward(mol, self.args)  # 这里调用奖励函数

            else:
                self.Vs[s] = get_valid_actions(mol)
                if len(self.Vs[s]) == 0:
                    self.Es[s] = -1
                else:
                    self.Es[s] = calculate_reward(mol, self.args)  # 这里调用奖励函数


        # Return value for terminal state
        if self.Es[s] != 0:
            return -self.Es[s]
        
        # Evaluate leaf node with neural network
        if s not in self.Ps:
            data = smiles_to_pyg_data(s)
            data.batch = torch.tensor([0], dtype=torch.long)

            self.nnet.eval()
            with torch.no_grad():
                P_split, V = self.nnet(Batch.from_data_list([data]))
            self.nnet.train()

            # Map policy to valid actions
            valid_actions = self.Vs[s]
            heavy_indices = [a[0] for a in valid_actions]
            P_atom = P_split[0].cpu().numpy()

            P_action = []
            for hid in heavy_indices:
                if 0 <= hid < len(P_atom):
                    P_action.append(P_atom[hid])
                else:
                    P_action.append(-float("inf"))
            
            # Normalize policy
            P_action = np.array(P_action)
            if np.all(P_action == -float("inf")):
                P_action = np.ones_like(P_action) / len(P_action)
            else:
                P_action = np.exp(P_action - np.max(P_action))
                P_action = P_action / np.sum(P_action)

            self.Ps[s] = P_action
            self.Ns[s] = 0
            return -V.item()

        # Select best action using UCT
        valid_actions = self.Vs[s]
        cur_best = -float("inf")
        best_action = None

        for idx, a in enumerate(valid_actions):
            if (s, a) in self.Qsa:
                q = self.Qsa[(s, a)]
                p = self.Ps[s][idx]
                nsa = self.Nsa[(s, a)]
                uct = q + self.args["cpuct"] * p * math.sqrt(self.Ns[s]) / (1 + nsa)
            else:
                p = self.Ps[s][idx]
                uct = self.args["cpuct"] * p * math.sqrt(self.Ns[s] + self.EPS)

            if uct > cur_best:
                cur_best = uct
                best_action = a
        
        # Explore child node
        if best_action is None:
            raise ValueError(f"No valid actions for state {s}")
        next_mol = execute_action(mol, best_action)
        next_step = step + 1
        v = self.search(next_mol, next_step, copy_mol=True)

        # Backpropagate
        if (s, best_action) in self.Qsa:
            nsa = self.Nsa[(s, best_action)]
            self.Qsa[(s, best_action)] = (nsa * self.Qsa[(s, best_action)] + v) / (nsa + 1)
            self.Nsa[(s, best_action)] += 1
        else:
            self.Qsa[(s, best_action)] = v
            self.Nsa[(s, best_action)] = 1

        self.Ns[s] += 1
        return -v

# --------------------------
# 5. GCN Neural Network
# --------------------------
class AlphaZeroMolGCN(torch.nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 128, num_layers: int = 3):
        """
        GCN-based Policy-Value Network for molecule generation
        Args:
            input_dim: Atom feature dimension
            hidden_dim: GCN hidden layer dimension
            num_layers: Number of GCN layers
        """
        super().__init__()

        # GCN layers
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))

        self.relu = torch.nn.ReLU()

        # Policy head
        self.policy_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1)
        )

        # Value head
        self.value_head = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
            torch.nn.Tanh()
        )

    def forward(self, batch: Batch) -> tuple[list[torch.Tensor], torch.Tensor]:
        x, edge_index = batch.x, batch.edge_index

        # Feature extraction with GCN
        for conv in self.convs:
            x = conv(x, edge_index)
            x = self.relu(x)

        # Policy prediction
        P = self.policy_head(x).squeeze(-1)
        P_split = []
        for i in range(batch.num_graphs):
            mask = (batch.batch == i)
            P_split.append(P[mask])

        # Value prediction
        global_feat = global_add_pool(x, batch.batch)
        V = self.value_head(global_feat)

        return P_split, V

def self_play(mcts: MCTS, args: dict) -> list[tuple[Data, torch.Tensor, torch.Tensor]]:
    experience = []
    mol = init_methane()
    step = 0
    initial_smiles = Chem.MolToSmiles(mol)
    log.info(f"Self-play started: Initial molecule={initial_smiles}, Initial logP={calculate_logp(mol):.2f}")

    while step < args["max_steps"]:
        # reset MCTS befor any search
        mcts.reset()

        # Get action probabilities
        probs, valid_actions = mcts.get_action_prob(mol, step, temp=args["temp"])

        # Record experience
        data = smiles_to_pyg_data(Chem.MolToSmiles(mol))
        pi = torch.zeros(data.x.shape[0], dtype=torch.float32)
        for prob, action in zip(probs, valid_actions):
            heavy_idx = action[0]
            if 0 <= heavy_idx < data.x.shape[0]:
                pi[heavy_idx] = prob
        experience.append((data, pi))

        # Select and execute action
        action_idx = np.random.choice(len(valid_actions), p=probs)
        selected_action = valid_actions[action_idx]
        mol = execute_action(mol, selected_action)
        step += 1

        # Log progress
        current_smiles = Chem.MolToSmiles(mol)
        current_logp = calculate_logp(mol)
        log.info(f"Self-play step {step}: SMILES={current_smiles}, logP={current_logp:.2f}")

    # record last step mol 
    ff.write(f"{current_smiles}  {current_logp}\n")

    # Calculate final reward
    final_logp = calculate_logp(mol)
    final_reward = calculate_reward(mol, args)  # 这里调用奖励函数

    #z = torch.tensor([1.0 if final_logp > 2.0 else -1.0], dtype=torch.float32)
    z = torch.tensor([final_reward], dtype=torch.float32)  # 奖励值作为目标值

    final_smiles = Chem.MolToSmiles(mol)
    log.info(f"Self-play finished: Total steps={step}, Final molecule={final_smiles}, logP={final_logp:.2f}, FinalReward/Z={final_reward}/{z.item()}")

    return [(data, pi, z) for data, pi in experience]


def train_nnet(
    nnet: torch.nn.Module,
    experience: list[tuple[Data, torch.Tensor, torch.Tensor]],
    args: dict,
    optimizer: torch.optim.Optimizer
) -> float:

    nnet.train()
    total_loss = 0.0
    np.random.shuffle(experience)
    batch_size = args["batch_size"]
    num_batches = len(experience) // batch_size

    if num_batches == 0:
        log.warning("Insufficient experience samples, skipping training")
        return 0.0

    for batch_idx in range(num_batches):
        # Prepare batch data
        batch_exp = experience[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        datas, pis, zs = zip(*batch_exp)

        batch = Batch.from_data_list(datas)
        batch_pi = torch.cat([pi[:data.x.shape[0]] for data, pi in zip(datas, pis)], dim=0)
        batch_z = torch.cat(zs, dim=0)

        # Move to device
        device = next(nnet.parameters()).device
        batch = batch.to(device)
        batch_pi = batch_pi.to(device)
        batch_z = batch_z.to(device)

        # Forward pass
        P_split, V = nnet(batch)
        batch_P = torch.cat(P_split, dim=0)

        # Calculate loss
        policy_loss = torch.nn.functional.cross_entropy(batch_P, batch_pi)
        value_loss = torch.nn.functional.mse_loss(V.squeeze(), batch_z)
        total_loss_batch = policy_loss + args["value_weight"] * value_loss

        # Backpropagation
        optimizer.zero_grad()
        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(nnet.parameters(), args["grad_clip"])
        optimizer.step()

        total_loss += total_loss_batch.item()

    avg_loss = total_loss / num_batches
    log.info(f"Training completed: Batches={num_batches}, Average loss={avg_loss:.4f}")
    return avg_loss

# --------------------------
# 7. Main Function
# --------------------------
def main(args: dict):
    """Main function to run the molecule generation pipeline"""
    # Device initialization
    device = torch.device("cpu")
    log.info(f"==============================================================================================")
    log.info(f"===== Starting Molecule Generation Training =====")
    log.info(f"Using device: {device}")
    log.info(f"Hyperparameters: {args}")


    # Initialize components
    nnet = AlphaZeroMolGCN(
        input_dim=args["input_dim"],
        hidden_dim=args["hidden_dim"],
        num_layers=args["num_layers"]
    ).to(device)

    optimizer = torch.optim.Adam(
        nnet.parameters(),
        lr=args["lr"],
        weight_decay=args["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args["lr_step"],
        gamma=0.5
    )

    mcts = MCTS(nnet=nnet, args=args)
    experience_pool = deque(maxlen=args["exp_pool_size"])

    # Training loop
    for epoch in range(args["num_epochs"]):
        log.info(f"\n===== Training Epoch {epoch+1}/{args['num_epochs']} =====")

        # Generate experience through self-play
        for sp_idx in range(args["num_self_play"]):
            log.info(f"----- Self Play Session {sp_idx+1}/{args['num_self_play']} -----")
            exp = self_play(mcts, args)
            experience_pool.extend(exp)
        log.info(f"Experience Pool Size: {len(experience_pool)}/{args['exp_pool_size']}")

        # Train model if enough experience
        if len(experience_pool) >= args["batch_size"] * 2:
            train_nnet(nnet, list(experience_pool), args, optimizer)
            scheduler.step()

        # Save model periodically
        if (epoch + 1) % args["save_interval"] == 0:
            model_path = f"epoch_{epoch+1}.pth"
            torch.save(nnet.state_dict(), model_path)
            log.info(f"Model saved to: {model_path}")

    # Final test (full exploitation)
    log.info("\n===== Final Test (Full Exploitation Mode) =====")
    mol = init_methane()
    step = 0
    while step < args["max_steps"]:
        probs, valid_actions = mcts.get_action_prob(mol, step, temp=0)
        best_idx = np.argmax(probs)
        best_action = valid_actions[best_idx]

        mol = execute_action(mol, best_action)
        step += 1

        current_smiles = Chem.MolToSmiles(mol)
        current_logp = calculate_logp(mol)
        log.info(f"Test Step {step}: SMILES={current_smiles}, logP={current_logp:.2f}, Action={best_action}")

    # Final results
    final_smiles = Chem.MolToSmiles(mol)
    final_logp = calculate_logp(mol)
    target_achieved = final_logp > 2.0
    log.info(f"\n===== Test Completed =====")
    log.info(f"Final Molecule SMILES: {final_smiles}")
    log.info(f"Final logP: {final_logp:.2f}")

# --------------------------
# 8. Entry Point
# --------------------------
if __name__ == "__main__":

    # add smile file saver
    ff = open('self_play.smiles', 'w')

    # Hyperparameter configuration
    config = {
        # Molecule Generation
        # C16-10359; C17-24894; C18-60523; C19-148284; C20-366319.

        "max_steps": 15,               # Maximum addition steps
        
        # MCTS
        "numMCTSSims": 300,            # MCTS simulations per decision
        "cpuct": 1.0,                  # Exploration coefficient
        "temp": 1.0,                   # Self-play temperature
        
        # Neural Network
        "input_dim": 5,                # Atom feature dimension
        "hidden_dim": 128,             # GCN hidden dimension
        "num_layers": 4,               # GCN layers
        
        # Training
        "lr": 0.001,                    # Learning rate
        "weight_decay": 1e-5,          # Weight decay
        "lr_step": 20,                 # LR decay step
        "batch_size": 32,              # Batch size
        "value_weight": 1.0,           # Value loss weight
        "grad_clip": 1.0,              # Gradient clipping
        "num_epochs": 100,             # Training epochs
        "num_self_play": 60,            # Self-play per epoch
        "exp_pool_size": 20000,        # Experience pool size
        "save_interval": 10            # Model save interval
    }

    main(config)


