"""
Bond Disproportion Vector (BDV) / SOAP Feature Generation and
Graph Neural Network (GNN) Energy Prediction


Workflow
--------
1. Read atomic structures from LAMMPS data files
2. Identify nearest neighbours using ASE
3. Compute Bond Disproportion Vector (BDV) descriptors (or SOAP)
4. Generate adjacency matrices describing atomic connectivity
5. Use a trained Graph Neural Network (GNN) to predict atomic site energies
6. Sum predicted site energies to obtain total structure energy

Required Input Files
--------------------
ccn0.data, ccn1.data  : Atomic structures (LAMMPS format)
model.pt              : Pre-trained GNN model

Generated Output Files
----------------------
CCN_bdvs.json         : BDV feature matrices
CCN_AMs.json          : Adjacency matrices
energy-ga.txt         : Predicted total energies
"""
# ==========================================================
# Import required libraries
# ==========================================================
import numpy as np
from ase.neighborlist import neighbor_list

# ==========================================================
# Utility Functions
# ==========================================================

def num_det(elements):
    num=int((len(elements)*(len(elements)+1))/2)
    return num

def number_det(atom,elements,crystal):
    '''

    '''
    num_types = len(elements)
    #for ionic structure

    if (crystal == 'rocksalt'):
        num_atom = int (len(atom)/2) #as half of the atoms are anion
    elif (crystal == 'fcc' or crystal == 'bcc' or crystal == 'hcp'):
        num_atom = len(atom)
    else:
        raise Exception("Crystal structure not implemented yet!")

    num_elem = num_atom/num_types

    #checking if total number of elements id divisible by type of elements
    check_int = isinstance(num_elem,int)
    num_each = []
    if(check_int == False):
        near_int = round(num_elem)
        for a in range(num_types):
            if(a == (num_types-1)):
                extra_num = near_int + (num_atom - (num_types * near_int))
                # By above, we make sure that whole number of atoms are for each species
                # which leads to an extra atom for last index 
                num_each.append(extra_num)
            else:
                num_each.append(near_int)
    if(check_int == True):
        for a in range(num_types):
            num_each.append(num_elem)

    return num_each

def pairs_gen(elements,num_pairs):
    """
    Generate all possible element bond pairs.

    Example:
    Fe-Fe, Fe-Ni, Fe-Cr, ...
    """
    pairs=[]
    for a in range(len(elements)):
        for b in range(a,len(elements)):
            pairs.append('{}-{}'.format(elements[a],elements[b]))
    return pairs

def cutoff_det(d,crystal,fluc_fact):
    ctoff = 0.
    if(crystal=="fcc"):
        ctoff = (d/(np.sqrt(2))) + fluc_fact
        return ctoff
    elif(crystal=="bcc"):
        ctoff = ((np.sqrt(3)*d)/(2.)) + fluc_fact
        return ctoff
    elif(crystal=="hcp"):
        ctoff = d + fluc_fact
        return ctoff
    elif (crystal == 'rocksalt'):
        #1NN for rocksalt is d/2, while 2NN is d/sqrt(2)
        ctoff = d/1.414 + fluc_fact
        return ctoff
    else:
        raise Exception('Unknown input to cutoff det function')

def nn_dict_det(i,j):
    '''
    Parameter:
        i: Atom identity
        j: Nearest-neighbour (NN) of ith atom

    Returns:
        nn_dict: Dictionary with key (i) and values (NN atoms of i)
    '''
    nn_dict={}
    item_ear=-1
    for num,item in enumerate(i):
        if(item == item_ear):
            nnlist.append(j[num])
        elif(item != item_ear and num > 0 and num < len(i)):
            nn_dict[item_ear]=nnlist
            nnlist=[]
            nnlist.append(j[num])
            item_ear=item
        elif(item != item_ear and num == 0):
            nnlist=[]
            nnlist.append(j[num])
            item_ear=item
    nn_dict[item_ear]=nnlist
    return nn_dict

def bond_pair_count(pairs,i,j,elem_list):
    """
    Count number of bonds of each type
    around a given atom.
    """
    counter_val1=np.zeros(len(pairs)) #array to store the no of bonds.
    counter_val2=np.zeros(len(pairs))
    counter_val3=np.zeros(len(pairs))
    #generating the bond_pair list
    bond_pair = []
    #print ('{},{},{}'.format(len(i),len(j),len(elem_list))) #TODO remove
    for a in range(len(j)):
        #print ('{},{}'.format(i[a],j[a])) #TODO remove this
        bond_pair.append('{}-{}'.format(elem_list[i],elem_list[j[a]]))
    for b,c in enumerate(pairs):
        counter_val1[b]=bond_pair.count('{}-{}'.format(c.split('-')[0],c.split('-')[1]))
        counter_val2[b]=bond_pair.count('{}-{}'.format(c.split('-')[1],c.split('-')[0]))
        if (c.split('-')[0] != c.split('-')[1]): #unlike bond
            counter_val3[b]=counter_val1[b]+counter_val2[b]
        else:
            counter_val3[b]=counter_val1[b]
    return counter_val3

def maxnn_det(crystal):
    if(crystal=="bcc"):
        nn = 8
        return nn
    elif(crystal=="fcc" or crystal=="hcp"):
        nn = 12
        return nn
    elif (crystal == 'rocksalt'):
        nn = 18
        return nn
    else:
        raise Exception('Unknown input to maxnn_det function')
def ideal_bv(iden_at,pairs,cn,elements):
    '''
    Parameters
    ----------
    iden_at: str 
        Identity of the central atom
    pairs: List 
        containing the identities of the  bonds
    cn: int
        coordination number
    elements: list
        list of elements 
    '''
    nonzero = [a for a,b in enumerate(pairs) if b.split('-')[0] == iden_at or b.split('-')[1] == iden_at]

    id_bv = np.zeros(len(pairs))
    for a in range(len(pairs)):
        for b in nonzero:
            if (a == b):
                id_bv[a] = cn/len(elements)
            else:
                pass
    return id_bv
def atom_count(i,j,elem_list,elements):
    '''

    '''
    counter_val=np.zeros(len(elements)) #array to store the no of atoms in the 1st NN.
    atoms_listNN = []
    for a in range(len(j)):
        atoms_listNN.append(elem_list[j[a]])
        for b,c in enumerate(elements):
            counter_val[b] = atoms_listNN.count('{}'.format(c))
    return counter_val
 
# ==========================================================
# System Parameters
# ==========================================================
   
elements = ['Fe','Ni','Cr','Co','Al']
lat_param = 3.654
fluc = 0.3
crystal = 'fcc'
num_pairs = num_det(elements)
num_like = len(elements)
num_unlike = num_pairs - num_like
pairs=[]
#generating bonding pairs
pairs = pairs_gen(elements,num_pairs)
cutoff = cutoff_det(lat_param,crystal,fluc)

# ==========================================================
# Read Atomic Structures and Generate BDV Features
# ==========================================================

from ase.io import lammpsdata,write
from ase.build import bulk
from sklearn.feature_extraction.text import TfidfTransformer

num_files = 2
bdvs = []
for val in range(num_files):
    bdv = []
    at = lammpsdata.read_lammps_data('ccn{}.data'.format(val),style='atomic',Z_of_type={1:26,2:28,3:24,4:27,5:13})
    i,j = neighbor_list('ij',at,cutoff)
    cn=int (len(i)/len(at))
    #print (cn)
    #TEST to ensure the right CN
    cnmax = maxnn_det(crystal)
    if(cnmax < cn):
        raise Exception("Decrease fluc_fact to make CN right!\n")
        
    if(cnmax > cn):
        raise Exception("Increase the fluc_fact to make CN right!\n")
        
    nn_dict = nn_dict_det(i,j)
    elem_list = at.get_chemical_symbols()
    
    # Compute BDV for each atom
    
    for val2 in range(len(elem_list)):
        count_bond = bond_pair_count(pairs,val2,nn_dict[val2],elem_list) #atom_count(val2,nn_dict[val2],elem_list,elements) 
        bd = count_bond - ideal_bv(elem_list[val2],pairs,cn,elements) 
        bdv.append(bd) #bd
    # Apply TF-IDF transformation
    #uncomment this for the featurisation
    tfidf = TfidfTransformer()
    X_tfidf = np.round(tfidf.fit_transform(bdv).astype(np.float64),3)
    bdvs.append(X_tfidf.toarray()) #.toarray()
    
 # ==========================================================
# Save BDV Features
# ==========================================================   

#writting json file
import json
keyvals = [a for a in range(num_files)]
bdv_data = {}
#ac_data = {} #atom count in the 1st NN
#energy_data = {}
for val in range(num_files):
    #energy_data[keyvals[val]] = np.round(energies[val].astype(np.float64),3).tolist()#np.round(energies_mean_norm[val].astype(np.float64),3).tolist()#
    #print (bdvs[val])
    #ac_data[keyvals[val]] = np.round(bdvs[val].astype(np.float64),3).tolist()
    bdv_data[keyvals[val]] = np.round(bdvs[val].astype(np.float64),3).tolist()

#print (bdvs[0])
#print (np.round(bdvs[17].astype(np.float64),3).tolist())
#with open('CoCrNi_ac.json','w') as fp:
#    json.dump(ac_data, fp) 
with open('CCN_bdvs.json','w') as fp:
    json.dump(bdv_data, fp)
# Read and print the contents of CCN_bdv.json
#print("\nContents of CCN_bdvs.json:")
#with open('CCN_bdvs.json', 'r') as fp:
    #bdv_loaded = json.load(fp)
    #print(json.dumps(bdv_loaded, indent=2))  
    
# ==========================================================
# Adjacency Matrix Generation
# ==========================================================

num_atoms = 108
def weight(a,b,elem_list,elements):
    '''

    '''
    rule = [1,1] #[same,different] hard-coding, need to be properly defined.
    ele_dic = {} #key: element, value: position in the element list 
    for num,val in enumerate(elements):
        ele_dic[val] = num

    if (elem_list[a] == elem_list[b]):
        wt = rule[0]
    else:
        wt = rule[1]
    return wt
AMss= []
size = num_atoms #or j
for val in range(num_files):
    AMs = []
    for val2 in range(num_atoms):
        AM = [0] * size #initialisation of list with zeros. one to be added for nearest-neighbour
        for val3 in nn_dict[val2]:
            value = weight(val3,val2,elem_list,elements)
            AM[val3] = int(value)
        AMs.append(AM)
    AMss.append(AMs)
#print (AMss[0][1])
    
am_data = {} 
for val in range(num_files):
    am_data[keyvals[val]] = AMss[val]
with open('CCN_AMs.json','w') as fp:
    json.dump(am_data,fp)

# Read the file
with open('CCN_AMs.json', 'r') as fp:
    am_loaded = json.load(fp)

#print("First 10 entries of CCN_AMs.json:")
#for k in list(am_loaded.keys())[:10]:
    #print(f"{k}: {am_loaded[k]}")

# ==========================================================
# Load Trained GNN Model
# ==========================================================

import torch
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
import json
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
import torch.nn.functional as F
from torch_geometric.nn import GraphConv
import json
import numpy as np

# ========== ADD THIS CLASS DEFINITION ========== #
class GNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels_list, dropout_prob=0.5):
        super(GNN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.dropout_prob = dropout_prob

        prev_channels = in_channels
        for hidden_channels in hidden_channels_list:
            self.convs.append(GraphConv(prev_channels, hidden_channels))
            prev_channels = hidden_channels

        self.output_layer = torch.nn.Linear(prev_channels, 1)

    def forward(self, x, edge_index, edge_weight, batch):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.leaky_relu(x, negative_slope=0.05)
            x = F.dropout(x, p=self.dropout_prob, training=self.training)
        x = self.output_layer(x)
        x = F.leaky_relu(x, negative_slope=0.05)
        return x.squeeze()
        
# Load the trained model
model = torch.load("model.pt", weights_only=False)
model.eval()

#  Load your new input JSON files (with 2 configurations)
with open('CCN_bdvs.json') as inp:
    data_bdv = json.load(inp)
with open('CCN_AMs.json') as inp:
    data_am = json.load(inp)

# Optional: If you have true labels for comparison
try:
    with open('NEW_energy.json') as inp:
        data_energy = json.load(inp)
    has_labels = True
except FileNotFoundError:
    has_labels = False

sum_pred_list = []

# 3. Loop over the 2 configurations and predict
num_graphs = 2  # Only 2 configurations
for idx in range(num_graphs):
    feature_array = np.array(data_bdv[str(idx)])
    adj_array = np.array(data_am[str(idx)])
    adj_tensor = torch.tensor(adj_array, dtype=torch.float)
    edge_index, edge_weight = dense_to_sparse(adj_tensor) 
    features = torch.tensor(feature_array, dtype=torch.float)
    graph = Data(x=features, edge_index=edge_index, edge_weight=edge_weight)
    batch = torch.zeros(graph.x.size(0), dtype=torch.long)

    with torch.no_grad():
        pred = model(graph.x, graph.edge_index, graph.edge_weight, batch)
        print(f"Graph {idx} prediction:", pred.numpy())
        sum_pred = pred.sum().item()
        #print(f"Sum of predicted energies for Graph {idx}: {sum_pred}")
        sum_pred_list.append(sum_pred)

# ==========================================================
# Save Total Energies
# ==========================================================

with open('energy-ga.txt', 'w') as file:
    for sum_pred in sum_pred_list:
        file.write(str(sum_pred) + '\n')
