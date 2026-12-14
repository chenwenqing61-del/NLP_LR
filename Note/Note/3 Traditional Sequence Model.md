在NLP中，**词语的顺序**对于理解句子的含义至关重要。虽然词向量能够表示词语的语义，但它本身并不包含词语之间的顺序信息
### 1 RNN(Recurrent Neural Network)
**逐个读取句子中的词语**，并在每一步结合当前词与前面的上下文信息，不断更新对句子的理解。 **循环建模上下文**

#### 1.1 基本结构
RNN的核心结构是一个具有循环连接的隐藏层，并以 **时间步(Time step)** 为单位，依次处理输入序列的每个token
每一个时间步的输入为**当前token词向量**和**上一个时间步的隐藏状态**，计算得到**当前隐藏层输出**，并传递给下一个时间步
$$h_t=tanh(x_tW_x+h_{t-1}W_h+b)$$
 $其中,x_t∈R^{B×D},W_x∈R^{D×H},h∈R^{B×H},W_h∈R^{H×H},b∈R^{B×H}$

**神经网络图**：
![[Pasted image 20260806195851.png]]

#### 1.2 RNN的多层结构
为了让模型能够捕捉更加复杂的语言特征，可以将**多个RNN按层进行堆叠**，使不同层学习不同层次的语义信息。
- **假设**：底层网络更容易捕捉**局部信息**，高层网络能学习更加抽象的**语义信息**
- **结构**：多层RNN结构中，每一层的输出序列作为下一层的输入序列。其中，最底层接受原始输入，最顶层作为最终结果
![[Pasted image 20260806201809.png|396]]

#### 1.3 RNN双向结构
**前面的RNN都只能考虑当前token上文的信息但没有考虑下文信息**
但在一些任务有明显的限制，比如在序列标注任务，模型需要为每一个token预测一个标签，只有前文无法对一些词进行预测
```
他在苹果上班  #如果只有上文信息，就无法判断“苹果”是一个企业还是水果
```

而双向RNN，**每一个时间步同时利用前文和后文的信息**，从而获得更全面的上下文信息
- **正向RNN**：正时间顺序处理序列   从前向后
- **反向RNN**：逆时间顺序处理序列   从后向前
每个时间步的输出，是**正向和反向隐藏状态的组合**
![[Pasted image 20260806203923.png]]

#### 1.4 多层+双向RNN结构

多层与双向进行结合使用：**每一层是一个双向RNN** **层与层之间连接与多层RNN相同**
![[Pasted image 20260806204251.png|529]]

#### 1.5 RNN使用
Pytorch中提供了使用RNN的模块`torch.nn.RNN`

**调用RNN的参数说明**：
```
torch.nn.RNN(
	input_size,   #每个时间步的输入特征维度（词向量维度）
	output_size,   #隐藏状态维度
	num_layer=1,    #几层RNN
	nonlinearity="tanh",   #激活函数只能选择"tanh"和"relu"
	bias=True,    #是否使用偏置，默认True
	batch_first=False,  #输入张量是否为(batch,seq,feature),默认False表示(seq,batch,feature)
	dropout=0.0,   #随机失活
	bidirectional=False,   #是否为双向RNN，默认为False
	device=None, #模块的初始化设备，'cpu'/'gpu'
	dtype=None    #模块初始化时的默认数据类型
)
```

**输入输出**
```
rnn = torch.nn.RNN()
output,h_n = rnn(input,h_0)
```
- 输入序列形状为`(seq_len,batch_size,input_size)`；若`batch_first=True`，形状为`(batch_szie,seq_len,input_size)`
- $h_0$ 为初始化隐藏层状态，**可选**
- output：为RNN的输出，包含**最后一层**每个时间步的隐藏状态，形状为`(seq_len,batch_size,num_direction × hidden_size)`,若`batch_first=True`，则形状为`(batch_size,seq_len,num_direction × hidden_size)`
- $h_n$最后一个时间步的隐藏状态，包含每一层的每个方向，形状为`(num_layers × num_direction,batch_size,hidden_size)`

#### 1.6 存在问题

**长期依赖建模困难**
即在训练序列很长，模型难以有效学习早期序列对输出的影响。而问题的根本原因是存在**梯度消失和梯度下降**

训练RNN时，采用**时间反向传播**方法，梯度需要在每个时间步上不断链式传播，即每一个序列对$W_h$的更新都有贡献
$$\frac{\partial l}{\partial W_h}
=
\frac{\partial l}{\partial h_t}\cdot\frac{\partial h_t}{\partial W_h}
+
\frac{\partial l}{\partial h_{t-1}}\cdot\frac{\partial h_{t-1}}{\partial W_h}
+
\frac{\partial l}{\partial h_{t-2}}\cdot\frac{\partial h_{t-2}}{\partial W_h}
+\cdots+
\frac{\partial l}{\partial h_2}\cdot\frac{\partial h_2}{\partial W_h}
+
\frac{\partial l}{\partial h_1}\cdot\frac{\partial h_1}{\partial W_h}$$
展开一项早期路径：
$$\frac{\partial l}{\partial h_1}·\frac{\partial h_1}{\partial W_h}=\frac{\partial l}{h_t}·\frac{\partial h_t}{\partial h_{t-1}}·{·······}\frac{\partial h_3}{\partial h_2}·\frac{\partial h_2}{\partial h_1}·\frac{\partial h_1}{\partial W_h} $$
而对于其中一项$\frac{\partial h_t}{\partial h_{t-1}}$，而$h_t=tanh(u_t)$，因此可得$$\frac{\partial h_t}{\partial h_{t-1}}=tanh'(u_t)·W_h$$
**则最终得到的式子里面有多项$tanh(u_t)·W_h$相乘，$tanh'在[0,1)$之间
若$W_h$也小于1，那么早期值就会随指数级衰减，并迅速接近于0，导致梯度消失**。**那么总的梯度值就只会受到最近时间步的输入影响，即$W_h$的更新时，早期输入的信息几乎不会产生贡献**
**若$W_h$大于1(使得$tanh(u_t)·W_h$>1)，那么经过多次连乘，早期路径就随指数级增长，导致梯度爆炸。**

### 2 LSTM

为了缓解RNN梯度消失或者梯度爆炸的问题，提出了**长短期记忆网络(Long Short-Term Memory,LSTM)**

#### 2.1 基本结构

LSTM引入了**特殊的记忆单元(Memory Cell)**，有效提升了模型对长序列依赖关系的建模能力。
其内部主要结构，其中$C_i$为记忆单元：
![[Pasted image 20260808142319.png|655]]
核心结构为三个门结构：**遗忘门、输入门、输出门**

##### 2.1.1 记忆单元

记忆单元是缓解**梯度消失和梯度下降**问题的核心，负责在序列中长期保存关键信息，在**多个时间内步之间直接传递信息**
![[Pasted image 20260807142720.png|643]]

##### 2.1.2 遗忘门(Forget Gate)

遗忘门决定当前时间步**要忘记多少过去的记忆**，根据上一个时间步的隐藏状态$h_{t-1}$和当前时间步输入$x_t$，生成一个**0~1的控制系数**，然后再与**上一个时间步的记忆单元**相乘(哈达玛积)$$f_t=sigmoid(h_{t-1}·W_h^f+x_t·W_x^f+b_f)$$
![[Pasted image 20260807215049.png|526]]



##### 2.1.3 输入门(Input Gate)

输入门控制**当前时间步的输入向记忆单元存入多少新的信息**。
![[Pasted image 20260807220338.png|491]]
当前时间步的信息计算公式：$$\tilde{h_t}=tanh(x_tW_x+h_{t-1}W_h+b)$$
输入门计算公式：$$i_t=sigmoid(h_{t-1}·W_h^i+x_i·W_x^i+b_i)$$
则得到**记忆单元**更新公式：$$C_t=C_{t-1}×f_t+\tilde{h_t}×i_t$$
##### 2.1.4 输出门(Output Gate)

输出门控制从**记忆单元**读取多少信息作为当前时间步的隐藏状态进行输出
![[Pasted image 20260808133233.png|577]]
输出门计算公式：$$o_t=sigmoid(h_{t-1}·W_t^o+x_t·W_x^o+b_o)$$

当前时间步输出的隐藏状态计算公式：$$h_t=o_t×tanh(C_t)$$
#### 2.2 LSTM如何缓解梯度消失和梯度下降

记忆单元公式为：$$C_t=f_t×C_{t-1}+i_t×\tilde{h_t}$$
因此$\frac{\partial C_t}{\partial C_{t-1}}=f_t$，则在反向传播时，沿着记忆单元的路径实际上是多个$f_t$进行相乘。虽然每个$f_t$都小于1，但通常非常接近于1。因为在一般任务中遗忘门都会"记得多，忘得少"，因此$f_t$的值通常较大

**因此整体衰减速度远小于传统RNN中隐藏状态链式传播的指数衰减**

#### 2.3 LSTM的多层结构

与RNN类似，LSTM也可以堆叠多个层构建更深的神经网络，增强模型对序列特征的建模能力。
在多层LSTM中，**每一层LSTM的输出隐藏状态作为下一层的输入隐藏状态，同时每一层都维护独立的记忆单元**。可以捕捉更复杂、更抽象的时序特征。

下面是三层LSTM结构：
![[Pasted image 20260808144127.png|549]]


#### 2.4 LSTM的双向结构

与RNN相似，LSTM也可以构建双向机制，利用序列的过去和未来信息，提升模型的建模能力。
两套独立的LSTM网络
- 正向 LSTM 按正时间顺序处理
- 逆向 LSTM 按逆时间顺序处理
**每一个时间步同时得到两个隐藏层，将他们拼接得到最终输出**
`进行拼接的隐藏层是同一位置的隐藏层`
![[Pasted image 20260808144629.png|565]]

#### 2.5 LSTM 多层+双向结构

有多层的LSTM，而每一层都是一个双向结构
![[Pasted image 20260808145024.png|542]]

#### 2.6 LSTM的使用
`torch.nn.LSTM(input_size,hiddne_size,num_layers=1,bias=True,batch_first=False,dropout=0.0,bidirectional=False,proj_size=0,device=None,dtype=None)`
大部分参数与RNN的参数意义相同，初始值也相同。
- **其中`proj_size`表示LSTM隐藏状态输出的投影维度**，就是对最终隐藏层状态$h_t$进行了**一次线性映射**映射为`proj_size`
	但是不会影响记忆单元的维度(仍然是hidden_size)

输入和输出
```
lstm = torch.nn.LSTM()
output,(h_n,c_n) = lstm(input,(h_0,c_0))
```
下面参数全部以batch_first=True进行说明
- input：`(batch_size,seq_len,input_size)`
- h_0和c_0：均是可选，对**隐藏状态和记忆单元进行初始化**，shape为`(num_layer*num_directions,batch_size,hidden_size)`
- output：**最后一层每一个时间步的隐藏状态**，`(batch_size,seq_len,num_directions*hidden_size)`
- $h_n和c_n$：分别表示最后一个时间步每一层每个方向的隐藏状态和细胞状态。shape为`(num_layers*num_directions,batch_size,hidden_size)`

#### 2.7 存在问题

**难以并行计算**
LSTM时间步之间具有强依赖性，即后一个时间步的输入依赖于前一个时间步的输出，无法进行并行加速

**参数量大，计算开销大**
LSTM相较于传统RNN包含看了多个门控机制，每个门控都需要独立计算，导致参数量和计算开销远大于RNN

**长期依赖建模依然有限**
即使LSTM缓解了RNN的梯度消失问题，但并不能完全消除，当序列极长时，模型依然难以有效捕捉较远的依赖关系
### 3 GRU(Gated Recurrent Unit)

**GRU保留了LSTM的门控机制思想、简化了LSTM的结构、降低计算成本、参数数量更少**

#### 3.1 基本结构

与LSTM相比，GRU做出的改进：
- 取消LSTM中独立的记忆单元，只保留隐藏状态
- 通过两个门控结构控制信息流动：重置门(Reset Gate)、更新门(Update Gate)

##### 3.1.1 重置门（Reset Gate）

**计算当前时间步信息时，作用在上一个时间步的隐藏状态，用于控制遗忘多少旧信息**
![[Pasted image 20260812113102.png|517]]

**重置门计算公式**
$$r_t=sigmoid(h_{t-1}*W_h^r+x_t*W_x^r+b_r)$$
**当前时间步信息（候选隐藏状态）计算公式**
$$\tilde{h_t}=tanh((r_t·h_{t-1})*W_h+x_t*W_x+b)$$

##### 3.1.2 更新门（Updata Gate）

**在计算当前时间步最终隐藏状态时，分别作用与上一个时间步的隐藏状态和当前计算出的候选隐藏状态$\tilde{h_t}$，用于控制保留多少旧信息，引入多少新信息**

**更新门计算公式**
$$z_t = sigmoid(h_{t-1}*W_h^z+x_t*W_x^z+b_z)$$
**最终隐藏状态的计算公式**
$$h_t=z_t·h_{t-1}+(E-z_t)·\tilde{h_t}$$


#### 3.2 GRU的多层结构、双向结构、多层+双向结构

与前面的LSTM结构类似，这里不多做赘述。
**带有双向结构的GRU隐藏层输出是两个方向的拼接**
![[Pasted image 20260812124759.png|362]]

#### 3.3 API使用

`torch.nn.GRU`是Pytorch中实现门控循环单元的模块
```
torch.nn.GRU(
	input_size,  词向量维度
	hidden_size,   隐藏状态维度
	num_layer,    层数
	bias=True,     是否需要bias
	batch_first=False,   为True时(batch_size,seq_len,input_size)
	dropout=0.0,     随机失活
	bidirectional=False,    是否双向
	device=None,    初始化设备
	dtype=None   默认数据类型
)
```

**输入输出**
```
gru = torch.nn.GRU()
output,h_n = gru(input,h_0)
------
input：输入序列  (batch_size,Seq_len,input_size)
h_0：初始化隐藏状态 (num_layer*num_directions,batch_size,hidden_size)
output：输出为最后一层所有时间步隐藏状态 (batch_size,seq_len,num_directions*hidden_size)
h_n：最后一个时间步的隐藏状态 (num_layer*num_direction,batch_size,hidden_size)
```

##### 3.4 存在问题

GRU在简化结构、提高训练效率方面表现优秀，但是对于超长依赖建模、并行计算方面仍然存在天然限制

