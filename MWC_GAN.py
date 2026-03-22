import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from einops.layers.torch import Rearrange




class SeparableBlock(nn.Module):
    def __init__(self, in_channels, out_channels, N1=16, d=2, kernel_length=64, stride=1):
        super().__init__()
        self.stride = stride
        self.pointwise = nn.Conv1d(in_channels, N1, kernel_size=1, bias=False)

        if stride == 2:
            padding = (kernel_length - 2) // 2
        else:
            padding = kernel_length // 2

        self.depthwise = nn.Conv1d(
            N1, d * N1,
            kernel_size=kernel_length,
            padding=padding,
            groups=N1,
            bias=False,
            stride=stride
        )
        self.project = nn.Conv1d(d * N1, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, x):
        x = self.pointwise(x)
        x = self.depthwise(x)
        x = self.project(x)
        x = self.bn(x)
        x = self.act(x)
        return x



class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.d_k = emb_size // num_heads

        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x, mask=None):
        # x: (batch, time, emb_size)
        queries = rearrange(self.queries(x), "b t (h d) -> b h t d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b t (h d) -> b h d t", h=self.num_heads)
        values = rearrange(self.values(x), "b t (h d) -> b h t d", h=self.num_heads)

        energy = torch.matmul(queries, keys)  # (b, h, t, t)

        if mask is not None:
            fill_value = torch.finfo(energy.dtype).min
            energy = energy.masked_fill(~mask, fill_value)

        scaling = self.d_k ** 0.5
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)

        out = torch.einsum('b h t s, b h s d -> b h t d', att, values)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.projection(out)
    

class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return x + self.fn(x, **kwargs)

class Swish(nn.Module):
    def forward(self, x):
        return x * x.sigmoid()

class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            Swish(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class MultiHeadAttn_Generator_Block(nn.Sequential):
    def __init__(self, emb_size, num_heads=8, drop_p=0.1,
                 forward_expansion=1, forward_drop_p=0.1):
        super().__init__(
            Rearrange('n c t -> n t c'),         
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            )),
            Rearrange('n t c -> n c t'),        
        )



class MWCGAN_Generator(nn.Module):
    def __init__(self, data_num=512, in_channels=1, N1=16, d=2, kernel_length=64):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2)
        )
        self.pool1 = nn.AvgPool1d(2, stride=2)
        self.sep2 = SeparableBlock(32, 64, N1, d, kernel_length, stride=2)
        self.trans2 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=32),
            nn.Conv1d(32, 64, 3, 2, 1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2)
        )
        self.ffm2 = nn.Sequential(
            nn.Conv1d(128, 64, 3, 1, 1),
            nn.BatchNorm1d(64)
        )
        self.sep3 = SeparableBlock(64, 128, N1, d, kernel_length, stride=2)
        self.trans3 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=64),
            nn.Conv1d(64, 128, 3, 2, 1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2)
        )
        self.ffm3 = nn.Sequential(
            nn.Conv1d(256, 128, 3, 1, 1),
            nn.BatchNorm1d(128)
        )
        self.sep4 = SeparableBlock(128, 256, N1, d, kernel_length, stride=2)
        self.trans4 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=128),
            nn.Conv1d(128, 256, 3, 2, 1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )
        self.ffm4 = nn.Sequential(
            nn.Conv1d(512, 256, 3, 1, 1),
            nn.BatchNorm1d(256)
        )
        self.sep5 = SeparableBlock(256, 512, N1, d, kernel_length, stride=2)
        self.trans5 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=256),
            nn.Conv1d(256, 512, 3, 2, 1),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2)
        )
        self.ffm5 = nn.Sequential(
            nn.Conv1d(1024, 512, 3, 1, 1),
            nn.BatchNorm1d(512)
        )
        self.sep6 = SeparableBlock(512, 1024, N1, d, kernel_length, stride=2)
        self.trans6 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=512),
            nn.Conv1d(512, 1024, 3, 2, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )
        self.ffm6 = nn.Sequential(
            nn.Conv1d(2048, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024)
        )

        # Final conv block
        self.block7 = nn.Sequential(
            nn.Conv1d(1024, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Conv1d(1024, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )
        self._to_linear = None
        self.data_num = data_num

    def _get_flattened_size(self, x):
        with torch.no_grad():
            x = self.pool1(self.block1(x))
            x = self.ffm2(torch.cat((self.sep2(x), self.trans2(x)), dim=1))
            x = self.ffm3(torch.cat((self.sep3(x), self.trans3(x)), dim=1))
            x = self.ffm4(torch.cat((self.sep4(x), self.trans4(x)), dim=1))
            x = self.ffm5(torch.cat((self.sep5(x), self.trans5(x)), dim=1))
            x = self.ffm6(torch.cat((self.sep6(x), self.trans6(x)), dim=1))
            x = self.block7(x)
            return x.numel() // x.size(0)  

    def forward(self, x):
        if self._to_linear is None:
            self._to_linear = self._get_flattened_size(x)
            self.linear = nn.Linear(self._to_linear, self.data_num).to(x.device)
        x = self.pool1(self.block1(x))
        x = self.ffm2(torch.cat((self.sep2(x), self.trans2(x)), dim=1))
        x = self.ffm3(torch.cat((self.sep3(x), self.trans3(x)), dim=1))
        x = self.ffm4(torch.cat((self.sep4(x), self.trans4(x)), dim=1))
        x = self.ffm5(torch.cat((self.sep5(x), self.trans5(x)), dim=1))
        x = self.ffm6(torch.cat((self.sep6(x), self.trans6(x)), dim=1))
        x = self.block7(x)
        x = x.flatten(1)
        return self.linear(x)
    

class SeparableCNNGenerator(nn.Module):
    def __init__(self, data_num=512, in_channels=1, N1=16, d=2, kernel_length=64):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2)
        )
        self.pool1 = nn.AvgPool1d(2, stride=2)
        self.sep2 = SeparableBlock(32, 64, N1, d, kernel_length, stride=2)
        self.sep3 = SeparableBlock(64, 128, N1, d, kernel_length, stride=2)
        self.sep4 = SeparableBlock(128, 256, N1, d, kernel_length, stride=2)
        self.sep5 = SeparableBlock(256, 512, N1, d, kernel_length, stride=2)
        self.sep6 = SeparableBlock(512, 1024, N1, d, kernel_length, stride=2)
        self.block7 = nn.Sequential(
            nn.Conv1d(1024, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Conv1d(1024, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )
        self._to_linear = None
        self.data_num = data_num

    def _get_flattened_size(self, x):
        with torch.no_grad():
            x = self.pool1(self.block1(x))
            x = self.sep2(x)
            x = self.sep3(x)
            x = self.sep4(x)
            x = self.sep5(x)
            x = self.sep6(x)
            x = self.block7(x)
            return x.numel() // x.size(0)

    def forward(self, x):
        if self._to_linear is None:
            self._to_linear = self._get_flattened_size(x)
            self.linear = nn.Linear(self._to_linear, self.data_num).to(x.device)

        x = self.pool1(self.block1(x))
        x = self.sep2(x)
        x = self.sep3(x)
        x = self.sep4(x)
        x = self.sep5(x)
        x = self.sep6(x)
        x = self.block7(x)
        x = x.flatten(1)
        return self.linear(x)


class MultiheadAttnOnlyGenerator(nn.Module):
    def __init__(self, data_num=512, in_channels=1, num_heads=8, drop_p=0.1):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 32, 3, 1, 1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2)
        )
        self.pool1 = nn.AvgPool1d(2, stride=2)
        self.trans2 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=32, num_heads=num_heads, drop_p=drop_p),
            nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2)
        )
        self.trans3 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=64, num_heads=num_heads, drop_p=drop_p),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2)
        )
        self.trans4 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=128, num_heads=num_heads, drop_p=drop_p),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )
        self.trans5 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=256, num_heads=num_heads, drop_p=drop_p),
            nn.Conv1d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2)
        )
        self.trans6 = nn.Sequential(
            MultiHeadAttn_Generator_Block(emb_size=512, num_heads=num_heads, drop_p=drop_p),
            nn.Conv1d(512, 1024, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )
        self.block7 = nn.Sequential(
            nn.Conv1d(1024, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Conv1d(1024, 1024, 3, 1, 1),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2)
        )

        self._to_linear = None
        self.data_num = data_num

    def _get_flattened_size(self, x):
        with torch.no_grad():
            x = self.pool1(self.block1(x))
            x = self.trans2(x)
            x = self.trans3(x)
            x = self.trans4(x)
            x = self.trans5(x)
            x = self.trans6(x)
            x = self.block7(x)
            return x.numel() // x.size(0)  

    def forward(self, x):
        if self._to_linear is None:
            self._to_linear = self._get_flattened_size(x)
            self.linear = nn.Linear(self._to_linear, self.data_num).to(x.device)
        x = self.pool1(self.block1(x))
        x = self.trans2(x)
        x = self.trans3(x)
        x = self.trans4(x)
        x = self.trans5(x)
        x = self.trans6(x)
        x = self.block7(x)
        x = x.flatten(1)
        return self.linear(x)




class ConditionalDiscriminator(nn.Module):
    def __init__(self):
        super(ConditionalDiscriminator, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=64, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(64), nn.LeakyReLU(0.2), 
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(128), nn.LeakyReLU(0.2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
        )
        self.model = nn.Sequential(
            nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, stride = 2,padding=1),
            nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
        )
        self.dense_layers = nn.Sequential(nn.Linear(1024, 1))

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(-2)
        
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        out = self.model(x3)
        out = out.view(out.size(0), -1)
        out = self.dense_layers(out)
       
        return out, x1, x2, x3
    

if __name__ == '__main__':
    model = MWCGAN_Generator(data_num=512, in_channels=1)
    dummy = torch.randn(4, 1, 512)          
    out = model(dummy)
    print("Output shape:", out.shape)     




