**SPEC：基于 Sketching 的 Fama-French 3-Factor美股建模加速方案**

**1. 项目背景**

本项目聚焦于 **Fama-French 3-Factor（FF3）模型** 在大规模美股数据上的建模效率问题。

FF3 是经典的资产定价模型，常用于解释股票超额收益与市场因子、规模因子、价值因子之间的关系。对单只股票而言，FF3 的建模通常可以写成：

r\_{i,t} - RF_t = alpha_i + beta\_{i,M}(Mkt-RF)\_t + beta\_{i,S}SMB_t + beta\_{i,H}HML_t + eps\_{i,t}

其中：

r\_{i,t}：股票 i 在日期 t 的收益率

RF_t：无风险利率

Mkt-RF_t：市场超额收益因子

SMB_t：规模因子

HML_t：价值因子

alpha_i, beta_i：需要估计的回归参数

当前已有原型代码已经实现了以下基础流程：

读取 FF3 因子数据

通过 yfinance 下载股票价格

计算日收益率与超额收益

对每只股票做 OLS 回归

输出 R^2、alpha、beta 以及拟合价格曲线

本项目将在此基础上，扩展到 **1000 只美股** 的统一实验，并研究基于 https://www.cs.cmu.edu/afs/cs/user/dwoodruf/www/cw15.pdf 的方法是否能加速 FF3 的拟合过程，提高generalization

**2. 项目目标**

本项目有两个核心目标：

**2.1 目标一：建立可复现的 FF3 baseline**

构造一个覆盖 1000 只美股的标准 FF3 实验流程，包括：

数据下载

样本筛选

训练/测试划分

baseline 拟合与评估

**2.2 目标二：利用 Sketching 和m estimator 拟合 FF3**

在 **不改变 FF3 模型定义**、**尽量不降低模型效果** 的前提下，引入 Sketching 和 m estimator （基于https://www.cs.cmu.edu/afs/cs/user/dwoodruf/www/cw15.pdf），对回归过程进行压缩和加速。

最终验证两个问题：

Sketching 是否能降低 FF3 的计算时间？

Sketching 后的结果是否在测试集上表现得更好？

**3. 项目范围与假设**

**3.1 范围**

本项目只关注以下内容：

美国股票市场

FF3 三因子模型

基于日频数据的回归建模

1000 只历史存在时间最长的股票

标准 OLS、Robust Regression（Huber m-estimator）以及基于 M-sketch 的 Huber sketch objective 的比较

**3.2 不在本期范围内的内容**

以下内容不作为本期核心目标：

更复杂的机器学习预测模型（如 LSTM、Transformer）

多因子扩展模型（如 FF5、Carhart4）

高频数据建模

交易策略回测与收益优化

**3.3 关键假设**

yfinance 可以提供足够完整的美股历史价格数据。

FF3 因子数据与股票收益数据能够按日期有效对齐。

选出的 1000 只股票具有足够长的历史窗口。

**4. 数据来源**

**4.1 股票价格数据**

使用 yfinance 下载美股历史价格数据。

建议使用字段：

Adj Close

由价格序列计算日收益率：

r\_{i,t} = P\_{i,t} / P\_{i,t-1} - 1

实验中统一转换为百分比或小数形式，但整个项目内必须保持单位一致。

**4.2 FF3 因子数据**

使用 https://github.com/fischlerben/Algorithmic-Trading-Project/blob/main/Resources/french_fama.csv 提供的 Fama-French 三因子数据，包含：

Mkt-RF

SMB

HML

RF

这些因子与股票收益必须在交易日维度上对齐。

**4.3 股票池筛选**

需要先构建一个候选美股 universe，然后根据历史数据长度筛选出 **存在时间最长的 1000 只股票**。

筛选原则建议如下：

股票必须能在 yfinance 中成功下载到历史价格。

有效交易日数量越多，排序越靠前。

可以用退市的股票。

最终固定 1000 只股票，形成后续所有实验统一使用的股票池。

输出应包含一份股票池清单文件，例如：

selected_1000_tickers.csv

**5. 问题定义**

**5.1 baseline 问题定义**

对于每只股票 i，给定对齐后的时间序列样本：

设计矩阵 X_i ∈ R^{T_i x 4}

响应变量 y_i ∈ R^{T_i}

其中：

第一列为常数项 1

后三列分别为 Mkt-RF、SMB、HML

y_i = r\_{i,t} - RF_t

标准 OLS 解为：

hat(theta)\_i = argmin_theta \|\|X_i theta - y_i\|\|\_2^2

其中参数向量：

theta_i = \[alpha_i, beta\_{i,M}, beta\_{i,S}, beta\_{i,H}\]

**5.2 sketching 问题定义**

引入一个 Sketching 矩阵 S_i ∈ R^{m_i x T_i}，其中 m_i \<\< T_i。对于 Huber 型 M-estimator，压缩后不再直接做普通的 sketched least squares，而是在 sketch 空间最小化加权 Huber 目标：

hat(theta)\_i^{sketch} = argmin_theta \sum_j w_j H((S_i X_i theta - S_i y_i)_j)

目标是：

显著减少求解时间

同时保持 hat(theta)\_i^{sketch} 与 hat(theta)\_i 尽量接近

保持测试集上的解释能力基本不变

**6. 方法设计**

**6.1 Baseline：标准 FF3 OLS**

baseline 采用标准最小二乘回归。

对每只股票：

下载价格数据

计算日收益率

与 FF3 因子按日期对齐

构造 X_i 与 y_i

按时间顺序对每支股票的有效数据单独切分： 80% 为 train，后 20% 为 test

在 train 上拟合 OLS

在 test 上评估模型效果

**6.1.1 为什么使用按时间顺序 80/20 划分**

虽然用户需求中指定了 80% train / 20% test，但由于这是时间序列数据，不能随机打乱。

因此本项目规定：

**按时间顺序切分**

训练集使用前 80% 日期

测试集使用后 20% 日期

**6.2 Sketching 方法：压缩回归样本**

本项目采用 data **sketch** + huber 作为核心加速方案。

核心思想是：

原始 OLS 需要在全部 T_i 个时间点上做拟合

Sketching 通过构造多层 bucket 化的压缩表示，把原始回归残差映射到更小的 sketch 空间中

在更小的 sketch 问题上求解 Huber 型回归参数

详见 https://www.cs.cmu.edu/afs/cs/user/dwoodruf/www/cw15.pdf

**6.3**

使用 data sketching 相对于OLS的加速效应可能不一定明显，但是相对于robust regression的时间成本值得比较

**7. 数据处理流程**

**7.1 数据下载**

获取美股 ticker

批量下载价格数据

缓存原始下载结果，避免反复请求 API

建议输出：

raw_prices.parquet

raw_prices_metadata.csv

**7.2 样本筛选**

统计每只股票有效历史长度（有效天数，中间有某几天缺的或者退市无所谓）

按长度降序排序

选择前 1000 只

固定股票池

**7.3 特征构造**

对于每只股票：

计算日收益率 r\_{i,t}

计算超额收益 y\_{i,t} = r\_{i,t} - RF_t

构造特征矩阵：

常数项

Mkt-RF

SMB

HML

删除缺失值

记录有效样本数

**8. 实验设计**

**8.1 实验一：Baseline**

**目标**

建立标准 FF3 结果，作为后续比较基线。

**输入**

固定 1000 只股票

FF3 因子数据

对齐后的日收益样本

**方法**

train 上拟合标准 OLS

test 上做解释评估

**输出**

对每只股票记录：

alpha

beta_mkt

beta_smb

beta_hml

train R^2

test R^2

train MSE

test MSE

单只股票拟合耗时

并统计全体 1000 只股票的：

平均 test R^2

中位数 test R^2

平均耗时

总耗时

**8.2 实验二: Robust Regression + Huber loss**

**8.3 实验三：Sketching + Huber loss**

**目标**

验证 Sketching+huber 能否加速 FF3 拟合，提高在测试集上的表现

**实验变量**

建议实验组：

rho = 0.1

rho = 0.2

rho = 0.3

rho = 0.5

**输出**

对每个实验组记录：

平均 train/test R^2

平均 train/test MSE

总运行时间

相对 baseline OSL 和 Robust Regression 的 speedup

**8.3 实验三：误差-速度折中曲线**

为了完整展示 Sketching 的价值，需要画出：

横轴：运行时间 / speedup

纵轴：效果损失（如 ΔR^2 或 ΔMSE）

从而回答：

压得更小是否真的更快？

更快之后损失是否可接受？

哪个 sketch ratio 是最优折中点？

**9. 评估指标**

**9.1 效果指标**

在训练和测试集上的

R^2

MSE

**9.2 效率指标**

1000 只股票总拟合时间

**13. 消融实验建议**

为了更有说服力，建议加入以下消融：

**13.1 不同 sketch ratio**

比较：

rho = 0.1

rho = 0.2

rho = 0.3

rho = 0.5

**14. 最终交付物**

本项目最终应交付：

一份固定的 1000 美股股票池清单

一套可复现的数据构建脚本

一个标准 FF3 baseline 实验

一个 Sketching 加速版实验

一份 baseline vs sketching 的对比结果表

一组可视化图表

一份汇报文档 / PPT

一份最终实验总结

**15. 一句话总结**

本项目要做的事情是：

**先在 1000 只历史最长的美股上建立标准 FF3 baseline，再通过 Sketching 压缩回归样本，加速 FF3 的拟合过程，并验证这种加速是否能够在保持模型效果基本不变的前提下成立。**
