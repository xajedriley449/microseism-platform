# 高能矿震概率预测论文实验代码

本快照对应《基于多视图融合的高能矿震时空概率预测研究》跨工作面整合稿。项目保留工作区中的相对目录，同一解释器可访问兄弟模块。主线、共享依赖和探索性代码的对应关系见 [PROJECTS.md](PROJECTS.md)。

本仓库保存可审阅源码、配置、依赖锁文件和少量不含逐震数据的聚合指标。用于论文回放的矿方目录、CAD/测量几何、配准数据、冻结权重、真实案例文件及训练产物需由授权持有人按 [REPRODUCE.md](REPRODUCE.md) 恢复。完整论文分数取决于原时间切分和冻结档案。源文件清单及字节哈希见 [SOURCE_MANIFEST.csv](SOURCE_MANIFEST.csv)。

## 运行最小测试

使用 Python 3.11。原实验环境的主要版本为 NumPy 1.24.0、Pandas 2.2.3、SciPy 1.14.1、Matplotlib 3.10.0、scikit-learn 1.7.1 和 PyTorch 2.1.1（原训练环境 CUDA 11.8）。各历史项目另有自身的依赖文件。

```powershell
python -m pip install -r requirements-smoke.txt
python smoke_test.py
```

合成测试检查纯工况情景的概率归一与次数守恒、历史窗的顺序不变性、三维联合场的平面边际改动上限。合成样本只用于软件验证。
