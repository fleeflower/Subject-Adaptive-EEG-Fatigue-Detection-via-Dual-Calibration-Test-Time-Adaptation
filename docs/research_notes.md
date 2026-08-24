# 跨受试者 EEG 警觉度识别：双重校准测试时自适应

## 1. 研究问题

本项目使用 `converted_vigilance_realistic`，包含 23 名受试者、20,355 个样本，输入格式为
`[N, 16, 5, 14, 14]`，目标为高/低警觉度二分类。严格按受试者划分训练、验证和测试集。

初步诊断发现，困难并非梯度消失，而是明显的跨受试者域偏移：

- 不同受试者类别先验差异很大；
- 固定阈值下，模型会对新受试者整体偏向某一类别；
- 部分受试者虽然全部被预测为类别 0，但 AUC 仍明显高于 0.5，说明排序信息存在，主要问题是分类边界偏移；
- 直接最小化预测熵会鼓励单类别高置信度解，已在原模型中观察到塌缩。

因此，本研究不再更新整个网络，而是借鉴计算机视觉中的保守 TTA，研究“冻结源模型，只调整类别模板和输出阈值”是否更适合跨受试者 EEG。

## 2. 文献依据

1. **TENT** 通过最小化测试预测熵更新归一化仿射参数，但该目标在类别先验偏移、相关数据流和小 batch 下存在塌缩风险。
   Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization*, ICLR 2021.
   https://openreview.net/pdf?id=uXl3bZLkr3c

2. **T3A** 不做反向传播，而是用低熵测试样本更新类别模板，再按样本到模板的距离分类，适合避免随机优化造成的灾难性失败。
   Iwasawa and Matsuo, *Test-Time Classifier Adjustment Module for Model-Agnostic Domain Generalization*, NeurIPS 2021.
   https://proceedings.neurips.cc/paper/2021/hash/1415fe9fea0fa1e45dddcff5682239a0-Abstract.html

3. **LAME** 不更新模型参数，只利用 batch 内特征相似图修正输出，是一种保守、参数较少的在线 TTA。
   Boudiaf et al., *Parameter-Free Online Test-Time Adaptation*, CVPR 2022.
   https://openaccess.thecvf.com/content/CVPR2022/html/Boudiaf_Parameter-Free_Online_Test-Time_Adaptation_CVPR_2022_paper.html

4. **EATA** 指出并非所有测试样本都适合熵最小化，需要过滤无信息/冗余样本并约束模型远离源权重。
   Niu et al., *Efficient Test-Time Model Adaptation without Forgetting*, ICML 2022.
   https://proceedings.mlr.press/v162/niu22a.html

5. **RoTTA/AdaContrast** 强调真实测试流具有时间相关性、类别比例变化和伪标签累积错误，需要类别平衡记忆或邻域投票。
   Yuan et al., *Robust Test-Time Adaptation in Dynamic Scenarios*, CVPR 2023.
   https://openaccess.thecvf.com/content/CVPR2023/html/Yuan_Robust_Test-Time_Adaptation_in_Dynamic_Scenarios_CVPR_2023_paper.html
   Chen et al., *Contrastive Test-Time Adaptation*, CVPR 2022.
   https://openaccess.thecvf.com/content/CVPR2022/html/Chen_Contrastive_Test-Time_Adaptation_CVPR_2022_paper.html

6. EEG 领域近期工作同样把跨受试者非平稳性、伪标签可靠性和在线适配视为主要瓶颈。SEED-VIG 原始工作提供了 EEG/EOG 警觉度估计数据；后续跨域睡眠分期和 MI-EEG 工作开始采用 teacher-student、特征库和置信度加权 TTA。
   Zheng and Lu, *A Multimodal Approach to Estimating Vigilance Using EEG and Forehead EOG*, Journal of Neural Engineering, 2017.
   https://bcmi.sjtu.edu.cn/home/blu/papers/2017/3.pdf

## 3. 提出的方法：Source-Anchored T3A with Subject Calibration

源分类器为 255 维统计特征上的 RBF-SVM。对目标受试者不使用任何标签。

### 3.1 源域锚定模板

保存训练数据两个类别的标准化特征中心 `mu_0, mu_1`。部署时仅需保存两个 255 维向量，不必保留源数据。

### 3.2 低熵支持集

先由源 RBF-SVM 产生目标样本概率和伪标签。对每个类别只保留预测熵最低的 100 个目标样本，降低错误伪标签污染。

### 3.3 模板调整

对类别 `c`，将源中心和低熵目标支持样本融合：

```text
mu'_c = Normalize(K * mu_c + sum_{i in S_c} Normalize(h_i))
```

根据目标特征与两个模板的余弦相似度差得到原型分数 `r(x)`，并与源 RBF 分数 `z(x)` 锚定融合：

```text
z_adapt(x) = 0.25 * z(x) + 0.75 * r(x)
```

### 3.4 Subject-specific Otsu 校准

对每个目标受试者的无标签适配分数，用 Otsu 双峰分割自动得到阈值 `tau_s`：

```text
y_hat = 1[z_adapt(x) >= tau_s]
```

该步骤只移动决策边界，不修改模型参数，也不直接最小化熵，因此不会主动把模型推向单类别高置信度解。

## 4. Seed=42 消融结果

| 方法 | Accuracy | Balanced Accuracy | F1 | AUC | Macro-subject F1 |
|---|---:|---:|---:|---:|---:|
| Source RBF | 70.20% | 64.56% | 0.492 | 0.680 | 0.399 |
| Subject Otsu | 68.79% | 69.92% | 0.661 | 0.680 | 0.625 |
| LAME | 59.94% | 50.11% | 0.004 | 0.652 | 0.003 |
| Neighbor refinement | 70.08% | 63.15% | 0.429 | 0.643 | 0.288 |
| Source-Anchored T3A | 71.13% | 65.71% | 0.515 | 0.719 | 0.438 |
| **T3A + Subject Otsu** | **74.32%** | **74.23%** | **0.698** | **0.719** | **0.638** |

LAME 的失败说明：在当前 EEG 特征中，“局部邻近样本应具有相同标签”的图流形假设并不稳定。T3A 提升 AUC，说明原型调整改善了排序；Otsu 进一步修正每个受试者的整体边界偏移。

## 5. 三个受试者划分的稳健性验证

T3A 参数固定为 seed=42 验证集选出的 `K=100, blend=0.75`，在其他划分中不重新调参。

| 方法 | Accuracy | Balanced Accuracy | F1 | AUC | Macro-subject F1 |
|---|---:|---:|---:|---:|---:|
| Source RBF | 64.29 ± 5.67% | 62.56 ± 4.11% | 0.571 ± 0.067 | 0.643 ± 0.057 | 0.512 ± 0.098 |
| T3A | 66.46 ± 4.80% | 64.64 ± 3.51% | 0.607 ± 0.075 | 0.673 ± 0.063 | 0.550 ± 0.098 |
| **T3A + Otsu** | **70.35 ± 4.40%** | **70.73 ± 4.08%** | **0.669 ± 0.050** | **0.673 ± 0.063** | **0.626 ± 0.058** |

相对源 RBF，完整方法平均提升：

- Accuracy：+6.05 个百分点；
- Balanced Accuracy：+8.17 个百分点；
- F1：+0.098；
- AUC：+0.030；
- Macro-subject F1：+0.114。

## 6. 结论与诚实边界

### 可以支持的结论

1. 当前跨受试者失败主要包含类别模板偏移和 subject-specific threshold shift，而不仅是特征不可分。
2. 梯度式熵最小化不适合当前类别先验变化明显的数据；无反传的原型/输出适配更稳定。
3. 源域锚定 T3A 改善排序，subject Otsu 改善阈值，两者作用互补。
4. 方法在三个不同受试者划分上均提升，初步排除了单一 split 偶然性。

### 目前不能过度声称的内容

1. 仅验证了 3 个随机划分，正式论文应补充 23-fold LOSO 或更多重复划分及显著性检验。
2. Otsu 当前使用一个受试者的完整测试 batch，属于 transductive/batch TTA；严格在线场景需改为 warm-up + 滚动窗口阈值。
3. 当前数据的 16 帧来自人工时间扩展，不能将结果直接解释为对真实 EEG 时序动态的建模提升。
4. 方法保存两个源类中心，因此是 privacy-light/source-statistics-assisted TTA，而不是严格 source-free TTA。
5. 开发过程中已查看当前测试划分，最终论文需要预注册协议或保留全新的未触碰测试划分。

## 7. 研究主线

> 我们发现跨受试者 EEG 警觉度识别的主要失效不是梯度消失，而是类别模板与决策阈值随受试者漂移；直接熵最小化会造成单类塌缩。因此提出无反传的源域锚定原型调整，并用无标签 subject-specific Otsu 校准边界，在三个受试者划分上将平均 balanced accuracy 从 62.56% 提升到 70.73%。
