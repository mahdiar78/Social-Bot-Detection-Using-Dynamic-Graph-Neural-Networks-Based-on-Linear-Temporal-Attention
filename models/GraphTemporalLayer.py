import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphTemporalLayer(nn.Module):
    def __init__(self,
                 hidden_dim,
                 n_heads,
                 dropout,
                 num_time_steps,
                 temporal_module_type):
        super(GraphTemporalLayer, self).__init__()
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // n_heads
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"

        self.temporal_module_type = temporal_module_type

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)

        self.feedforward_linear_1 = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.PReLU()
        self.feedforward_linear_2 = nn.Linear(hidden_dim, 2)
        self.dropout = nn.Dropout(dropout)
        
        self.num_time_steps = num_time_steps
        self.position_embedding_temporal = nn.Embedding(self.num_time_steps, hidden_dim)
        
        self.GRU = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.LSTM = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        self.init_weights()

    def feature_map(self, x):
        """Positive activation function (ELU+1) for linearizing the attention matrix multiplication"""
        return F.elu(x) + 1.0

    def forward(self, structural_output, position_embedding_clustering_coefficient,
                position_embedding_bidirectional_links_ratio, exist_nodes):
        if self.temporal_module_type == 'gru':
            gru_output, _ = self.GRU(structural_output)
            y = structural_output + gru_output
            return self.feed_forward(y)
        elif self.temporal_module_type == 'lstm':
            lstm_output, _ = self.LSTM(structural_output)
            y = structural_output + lstm_output
            return self.feed_forward(y)
        else:
            B, T, C = structural_output.shape

            pos_idx = torch.arange(0, T, device=structural_output.device).unsqueeze(0).expand(B, -1)
            pos_emb = self.position_embedding_temporal(pos_idx)

            temporal_inputs = (
                structural_output + 
                pos_emb + 
                position_embedding_clustering_coefficient + 
                position_embedding_bidirectional_links_ratio
            )
            norm_inputs = self.layer_norm1(temporal_inputs)

            q = self.q_proj(norm_inputs).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(norm_inputs).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(norm_inputs).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

            q = self.feature_map(q)
            k = self.feature_map(k)

            
            # k: [B, H, T, D], v: [B, H, T, D] -> kv: [B, H, T, D, D]
            kv = torch.einsum('bhtd,bhte->bhtde', k, v)
            kv_cum = torch.cumsum(kv, dim=2)  

            k_cum = torch.cumsum(k, dim=2)   

            num = torch.einsum('bhtd,bhtde->bhte', q, kv_cum)
            den = torch.einsum('bhtd,bhtd->bht', q, k_cum).unsqueeze(-1) + 1e-6

            context = num / den  # [B, Heads, T, Head_Dim]
            context = self.dropout(context)
            context = context.transpose(1, 2).contiguous().view(B, T, C)
            attn_out = self.out_proj(context)

            # Residual Connection
            x = self.layer_norm2(structural_output + attn_out)
            output = self.feed_forward(x)
            return output

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight.data)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.LayerNorm):
                module.weight.data.fill_(1.0)
                module.bias.data.zero_()

    def feed_forward(self, inputs):
        out = self.feedforward_linear_1(inputs)
        out = self.activation(out)
        out = self.feedforward_linear_2(out)
        return out








