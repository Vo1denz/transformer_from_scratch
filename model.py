import torch
import torch.nn as nn
import math 

class InputEmbeddings(nn.Module):
    def __init__(self, d_model:int, vocab_size:int):
        super().__init__() #this basically runs the parent class first using 'init'' , the parent class here is nn.module
        self.d_model = d_model #embedding dimension
        self.vocab_size = vocab_size #number of unique tokens we are considering , if ["hello", "world", "cat", "sat", "the"]  → vocab_size = 5 
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self,x):
        return self.embedding(x) * math.sqrt(self.d_model)   #multiply by squareroot of d for scaling the embeddings to positional encodings
    
class PositionalEncoding(nn.Module):

    def __init__(self,d_model:int, seq_len:int, dropout:float) -> None:
        super().init()
        self.d_model = d_model
        self.seq_len = seq_len                  # max no of tokens the model can handle in one sentence 
                                                 # "the cat sat on the mat"  →  6 tokens  →  seq_len must be >= 6
        self.dropout = nn.Dropout(dropout)

        #creating a matrix of shape (se_len , d_model)
        pe = torch.zeros(seq_len,d_model)  

        #create a vector of shape (seq_lem , d_model)
        position = torch.arange(0, seq_len, dtype= torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        #apply the sin to even positions
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self , x):
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)
        return self.dropout(x)
    
class LayerNormalization(nn.module):

    def __init__(sel, eps:float = 10**-6) -> None:
        super().__init__()
        self.eps = eps  # we use this in case the denominator has 0 or close to 0 value , the value becomes very big which will be hard to scale by the GPU OR CPU
        self.alpha = nn.Parameter(torch.ones(1)) #Multiplied
        self.bias = nn.Parameter(torch.zeros(1)) #Added

    def forward(self,x):
        mean = x.mean(dim = -1, keepdim= True)
        std = x.std(dim = -1, keepdim= True)
        return self.alpha  * (x - mean) / (std + self.eps) + self.bias
    
class FeedForwardBlock(nn.Module): #we basically send the inpput through an NN , and expand it, finding complex patterns to to learn and compresses back to original size 

    def __init__(self , d_model:int , d_ff:int, dropout:float) -> None: #d_model is input size and d_ff is output size
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)            
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff , d_model)

    def forward(self, x):
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))
    


class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, d_model:int , h:int, dropout:float) -> None:
        super().__init__()
        self.d_model = d_model
        self.h = h
        assert d_model % h == 0 

        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model) #Wq
        self.w_k = nn.Linear(d_model, d_model) #Wk
        self.w_v = nn.Linear(d_model, d_model) #Wv

        self.w_o = nn.Linear(d_model, d_model) #Wo
        self.dropout = nn.Dropout(dropout)
    
    def forward(self , q, k , v, mask):
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)
     
    



