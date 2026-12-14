![[Pasted image 20260902191741.png|372]]

Seq2Seq模型通过注意力机制取得一定提升，但由于整体结构依赖RNN，依然存在**计算效率低、难以建模长距离依赖以及无法并行运算**等限制
2017年，Google提出了Transformer架构，该模型完全摒弃了 RNN 结构，转而**使用注意力机制直接建模序列各位置之间的关系**

**注意力机制的优势**
- **注意力机制**允许解码器在生成每一个目标词时，根据当前解码状态选择**源序列中最相关的位置**，并据此融合信息。
- **注意力机制**的本质是在每一个目标位置上，**显式建模该位置与源序列中各位置之间的依赖关系**
- 注意力机制相比RNN，**其无需顺序计算，可并行处理，适合捕捉长距离依赖**

### 1 Transformer 核心理念
---
#### 1.1 Transformer 整体思想

![[Pasted image 20260902142000.png]]
- Transformer 延续 Seq2Seq 中的**编码器-解码器**设计理念，编码器负责对输入序列进行理解和表示，而解码器则根据编码器的输出逐步生成目标序列
- 同时也采用自回归方式生成目标序列，**不同在于每一步的输入为此前已生成的全部词，模型生成一个与输入长度相同的序列，但只取第一个作为当前预测结果**，直到生成\<eos>
- 此外，Transformer 的编码器和解码器分别由**多个结构相同的层堆叠而成**，从而提取更深层次的语义特征。**标准Transformer使用6 encoder + 6 decoder**

#### 1.2 编码器
---
**目的：理解输入序列的语义信息，并生成每个token的上下文表示，为解码器生成目标序列提供基础**
**构成：编码器由多个结构相同的编码器层堆叠而成**
每个编码器层的主要任务都是**对输入序列进行上下文建模，使每个位置都能融合来自整个序列的全局信息。** Encoder Layer 由两个子层构成：**自注意力字层 + 前馈神经网络子层**
- Self-Attention：用于捕捉序列各位置之间的依赖关系
- Feed-Forward：对每个位置的表示进行非线性变换，提示模型的表达能力

##### 1.2.1 自注意力层（Self-Attention）

![[Pasted image 20260902150721.png|547]]
**目的：建立各个位置之间的依赖关系，使得每个位置生成融合全局信息的表示**
**完整流程**
- 生成Query、Key、Value向量
- 计算位置间相关性
- 计算注意力权重
- 加权汇总生成输出
核心思想：**每个位置用自身Q，与整个序列中所以位置的Key向量进行相关性计算，从而得到注意力权重，并据此对对应V向量加权汇总，形成新的表示**

**(1) 生成Q,K,V向量**

![[Pasted image 20260902143550.png]]
**将输入序列中的每个位置表示映射为三个不同的向量：查询、键、值**
- **Query：当前词用于发起注意力匹配的向量**
- **Key：序列中每个位置的内容标识，用于与Query进行匹配**
- **Value：表示该位置携带的信息，用于加权汇总得到新的表示**

**三个向量的计算公式**
$$X×W_q=Q$$
$$X×W_k=K$$
$$X×W_v=V$$
$W_q,W_k,W_v都是可学习的参数矩阵$

**(2) 计算位置间相关性**

![[Pasted image 20260902145741.png]]
**模型使用每个位置的 Query 与所有位置 Key 向量进行相关性评分**
**评分函数**
$$score(i,j)=\frac{q_i*k_j}{\sqrt{d_k}}$$
$d_k表示Key向量的dimention，防止点积数值太大，影响softmax稳定性$
分数越高，说明第 i 个向量越关注第 j 个向量的信息

**(3) 计算注意力权重**

![[Pasted image 20260902145805.png]]
**得到每个位置与所有位置之间的相关性得分后，使用softmax函数进行归一化，形成一个有效的加权分布**

**(4) 加权汇总生成输出**

![[Pasted image 20260902150538.png]]
**模型根据注意力权重对所有位置的 Value 向量进行加权求和，得到每个位置融合全局信息后的新表达**

##### 1.2.2 多头自注意力计算过程

一个句子往往同时包含多种类型的语义关系，**要精确理解这种句子，模型需要同时识别并建模多种层次和类型的依赖关系**，但这些信息难以通过单一视角或一套注意力机制捕捉。**因此，引入多头注意力机制（Multi-Head-Attention）**
通过**多组独立的Query、Key、Value 投影**，让不同注意力头专注不同的语义关系，最后将各头的输出拼接融合

- **分别计算各头注意力**
- **合并多头注意力**

**(1) 分别计算各头注意力**

![[Pasted image 20260902151747.png|603]]

**(2) 合并多头注意力**

多个输出矩阵维度拼接，再乘以$W_o$得到最终多头注意力的输出
![[Pasted image 20260902151822.png|462]]

#### 1.2.3 前馈神经网络(Feed-Forward Network，FFN)

**紧跟在多头自注意力后面，对每个位置的表示进行逐位置、非线性的特征变换，进一步提升模型的建模能力**

**一个标准的 FFN 子层包含两个线性变换和一个非线性激活函数，中间使用 ReLU 进行激活**
$$FFN(x)=Linear(ReLU(Linear(x)))$$

##### 1.2.4 残差连接与层归一化

Transformer 的每个编码器中，每个子层，自注意力子层和前馈神经网络子层，其**输出都要经过残差连接(Residual Connection)+层归一化(Layer Normalization)**
- 残差连接用于缓解梯度消失
- 层归一化使得收敛更快，更平滑
先残差连接再层归一化

**(1) 残差连接**
**直接将子层的输入与输出相加**，能缓解深度神经网络的梯度消失问题
$$y=x+SubLayer(x)$$

**(2) 层归一化**
`其操作的对象是token，而非一整个序列`
**每个子层在残差连接后都会进行层归一化**
假设某一个token的特征向量为$x=[x^1,x^2,...,x^n]$ 其步骤是：
**首先，计算该向量所有特征维度的平均值**$$\mu=\frac{1}{d}\sum_{i=1}^{d}x^i$$
**其次，计算标准差**$$\sigma=\sqrt{\sum_{i=1}^{d}(x^i-\mu)}$$
**而后，对每个特征进行标准化变换**$$\hat{x^i=\frac{x^i-\mu}{\sigma+\epsilon}}，\epsilon是一个很小的常数$$
**最后，缩放和平移**$$LayerNorm(x^i)=γ^i·\hat{x^i}+\beta^i，里面的两个参数均为可学习参数$$
为了保证归一化后不会限制模型的表示能力

##### 1.2.5 位置编码

由于 Transformer 模型不按顺序处理序列，而是并行处理所有位置的信息，因此其无法捕捉词语之间的顺序关系，无法区分语序不同但词汇相同的句子。
**为了解决该问题，引入位置编码（Positional Encoding）** 为每个词引入一个表示其位置信息的向量，并将其与对应的词向量相加，作为模型输入的一部分。

Trancsformer 使用基于sin和cos函数的位置编码方式
$$PE_{(pos,2i)}=sin(\frac{pos}{10000^{\frac{2i}{d_{model}}}})$$
$$PE_{(pos,2i+1)}=cos(\frac{pos}{10000^{\frac{2i}{d_{model}}}})$$
- pos 是当前词在序列中的位置
- i 表示位置编码向量的维度索引，2i是偶数，2i+1为奇数
- $d_{model}$是词向量的维度大小
**即，该向量的偶维度使用正弦函数生成，奇维度使用余弦函数生成**

#### 1.3 解码器
---
**目的：根据解码器的输出，逐步生成目标序列中的每一个词**
采用自回归机制，每一步的输入由此前已生成的所有词组成，模型输出一个与当前输入长度相同的序列，只取最后一个位置的输出，作为当前时间步的预测结构，直到生成'\<eos>'
**解码器也有多个解码器层构成** 每个Decoder-Layer 包含三个子层：**Masked自注意力子层、编码器解码器注意力层(Encoder-Decoder)，前馈网络子层(FFN)**

- **Masked Self Attention** 用于建模当前位置与前文词之间的依赖关系，为了训练时模拟生成过程，引入遮盖机制(Masked)
- **Encoder-Decoder Attention** 用于建模当前解码位置与源序列各位置之间的依赖关系，**就是一个简单的Self-Attention机制**
- **Feed-Forward Network** 与编码器一样
每一个子层后面也都配有**残差连接与层归一化**；此外，decoder在**输入端**同样加入了**位置编码**，用于提供序列的位置信息；在**输出端**，解码器的隐藏向量送入一个线性连接层，映射为词表大小的向量，并通过 Softmax 生成一个概率分布，预测当前应输出的词
##### 1.3.1 Masked 自注意力子层（Masked-Self Attention）

![[Pasted image 20260902190003.png|557]]
**建模目标序列中当前位置与前文之间的依赖关系，为当前词提供上下文语义支持**
由于 Transformer 不具备隐藏层状态传递机制，无法在序列生成中保留上下文信息，因此**需要将已生成的所有词作为输入**
在推理阶段，我们只使用解码器最后一个位置的输出作为当前步的预测结果

**在训练阶段，为了提升效率，我们直接输入完整目标序列，同时预测每个位置的词** 但不加以限制的话(即直接使用自注意力子层)，模型在预测每个位置时会看到后面的词，因此引入**遮盖机制Masked**使模型无法看见后面的词
**实现：将注意力得分矩阵中当前位置对后续位置的评分设置为负无穷** 从而实现当前词只能看到它前面的词

##### 1.3.2 编码器-解码器注意力子层(Cross-Attention)

**建模目标序列与源语言序列各位置之间的依赖关系**
其本质就是一个简单的Self-Attention，**Q矩阵由解码器提供，K、V矩阵由编码器提供**
这里需要一套单独的$W_Q,W_K,W_V可训练的矩阵$


### 2 Transformer 模型训练与推理机制
---
**虽然 Transformer 的训练与推理阶段都是基于自回归生成机制，但是在实现方式上，训练与推理存在明显区别**

#### 2.1 模型训练

**Transformer 将目标序列整体输入解码器，并在每个位置同时进行预测**。并引入Mask，限制每个位置只能关注它前面的词

#### 2.2 模型推理

**推理时，模型每一步都要重新输入整个已生成序列，模型需要基于全量全文重新计算注意力分布，必须顺序执行，无法并行**

### 3 Transformer 的运用
---
官方`nn`库提供了 Transformer的完整encoder-decoder结构

#### 3.1 核心类解析

**nn.Transformer**
封装了完整的Transformer架构，由encoder和decoder组成。
- 适用于同时使用编码器和解码器的任务

**nn.TransformerEncoder**
实现 Transformer 编码器结构，由多个编码器层的堆叠而成
- 适用于加输入序列编码为上下文相关的表示

**nn.TransformerDecoder**
实现 Transformer 解码器结构，由多个解码器层堆叠而成
- 适用于基于编码结构逐步生成目标序列

**nn.TransformerEncoderLayer**
实现单个编码器子层结构，包含一个多头注意力子层和一个前馈神经网络子层，均带有残差连接和LayerNorm

**nn.TransformerDecoderLayer**
实现单个解码器子层结构，包含子注意力**Self-Attention**、Cross-Attention、前FFN，均带有Residual和LayerNorm

#### 3.2 Transformer 构造参数
---
**里面参数全为默认参数**
```
torch.nn.Transformer(
	d_model = 512,   编码器和解码器输入特征维度，词向量维度
	nhead = 8,    多头注意力的头数，要求能被d_model整除
	num_encoder_layer = 6,   编码器层数
	num_decoder_layer = 6,   解码器层数
	dim_feedforward = 2048,   前馈网络的隐藏层维度，默认为 d_model 的4倍
	dropout = 0.1,   作用于注意力层和前馈层，随机失活
	activation = 'relu',   选择激活函数
	custom_encoder = None,    自定义编码器模块
	custom_decoder = None,    自定义解码器模块
	layer_norm_eps = 1e-05,   LayerNorm层的 epsilon 值，防止除0
	batch_first = False,    若为True，输入和输出张量格式为(batch_size,seq_len,d_model);False则为(seq_lem,batch_szie,d_model)
	norm_first = False,    若为True，则将在Attention/FFN前执行normLayer
	bias = True,    若为False，则 Linear 和 LayerNorm不适用偏置
	device = None,   设备
	dtype = None   模型参数的数据类型
)
```
- **多头注意力的头数必须被d_model整除，因为多头注意力会把词向量分为nhead份**
- **activation：‘relu’或‘gelu’**

#### 3.3 Transformer.forward
---
nn.Transformer 封装了完整的前向传播逻辑，forward() 方法定义了encoder-decoder的执行流程。该函数接收源序列和目标序列
```
output = transformer(
	src = src_emb,
	tgt = tgt_emb,
	src_key_padding_mask = src_pad_mask,
	tgt_key_padding_mask = tgt_pad_mask,
	tgt_mask = tgt_mask
	memory_key_padding_mask = src-pad_mask
	)
```
**输入**
- **src**：源序列的嵌入表示，由词向量与位置编码相加得到，作为编码器的输入，形状为`(batch_size,src_len,d_model)`
- **tgt**：目标序列的嵌入表示，由词向量与位置编码相加得到，作为解码器输入，形状为`(batch_size,tgt_len,d_model)`
- **src_key_padding_mask**：用于编码器自注意力机制，用以屏蔽源序列中填充位置，防止模型计算注意力时关注无意义的内容，形状为`(batch_size,src_len)`， `True` 的位置表示被忽略
- **tgt_key_padding_mask**：用于解码器子注意力机制，用于屏蔽目标序列中填充位置，防止模型计算注意力时关注无意义内容，形状为`(batch_size,src_len)`， `True` 的位置表示被忽略
- **tgt_mask**：解码器自注意力机制，常用于训练阶段的自回归任务，防止模型关注当前位置之后的 token 避免信息泄露，形状为`(batch_size,tgt_len)` 的上三角矩阵， 类型为float 遮挡位置为-inf ，其余为0 
- **memeory_key_padding_mask**：交叉注意力机制中，用于屏蔽编码器输出中的pad位置，防止解码器关注源序列中的无效token

**输出**
解码器输出的隐藏状态序列，形状为`(batch_size,tgt_len,d_model)`，表示目标序列每个位置的上下文表示


#### 3.4 Transformer.encoder
---
`nn.Transformer` 模块中包含一个编码器部分，可通过 `transformer.encoder` 访问，本质是一个 `nn.TransformerEncoder`实例。通过forward 方法，对源序列进行编码，，提取上下文相关的语义特征

```
from torch import nn

transformer = nn.Transformer(
	d_mod = 512,
	nhead = 8,
	num_encoder_layers = 6,
	num_decoder_layers = 6,
	batch_first = True
)

memory = transformer.encoder(
	src = src_emb,
	src_key_padding_mask = src_pad_mask
)
```
**输入**
- src：源序列的嵌入表示，size:`(batch_size,src_len,d_model)`
- src_key_padding_mask：源序列自注意力机制的填充位置，size:`(batch_size,src_len)` ，为True时该位置被忽略
**输出**
- memory：编码器输出表示，size:`(batch_size,src_len,d_model)`

#### 3.5 Transformer.Deocder

通过`transformer.decoder`进行访问，其本质是一个nn.TransformerDecoder实例。通过forward，基于编码器的输出和目标序列的嵌入表示，逐步生成目标序列的各个token
```
from torch import nn

transformer = nn.Transformer(
	d_model = 512,
	num_encoder_layers = 6,
	num_decoder_layers = 6,
	nhead = 8,
	batch_first = True
)

memory = transformer.encoder(
	src = src_emb,
	src_key_padding_mask = src_pad_mask
)

output = transformer.decoder(
	tgt = tgt_emb,
	memory = memory,
	tgt_mask = tgt_mask,
	tgt_key_padding_mask = tgt_pad_mask,
	memory_key_padding_mask = src_pad_mask  # 源序列经过自注意力机制其pad位置不变换，因此在交叉注意力机制中位置不变
)
```
**输入**
- tgt：目标序列的嵌入表示，size：`(batch_size,tgt_len,d_model)`
- memory：解码器输出表示，size：`(batch_szie,src_len,d_model)`
- tgt_key_padding_mask：解码器自注意力机制中用于屏蔽目标序列的pad,size：`(batch_size,tgt_len)`
- memory_key_padding_mask：交叉注意力机制中用于解码器输出中的pad位置，size：`(batch_size,src_len)`
- tgt_mask：用于解码器的自注意力机制，为一个上三角矩阵，类型为float，遮挡位置为`-inf`，其余位置我0。也支持bool，True表示遮盖
**输出**
解码器输出的隐藏状态序列，形状为`(batch_size,tgt_len,d_model)`
















