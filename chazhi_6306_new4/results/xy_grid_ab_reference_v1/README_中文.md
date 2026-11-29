# 逐格纯XY是否超过AB历史活动：冻结缓存等面积配对检验

状态：`completed_and_stopped`。本任务只读使用冻结grid缓存；训练、optimizer、backward、神经前向均为0。

- validation grid：NLL=8.819877，5%覆盖=0.527778，均距=23.241m，P90=55.674m。
- validation H_AB：NLL=8.829155，5%覆盖=0.555556，均距=36.237m，P90=95.309m。
- validation 5%四模式：{'both': 16, 'grid_only': 3, 'AB_only': 4, 'neither': 13}。
- evaluation grid：NLL=8.537544，5%覆盖=0.690647，均距=7.201m，P90=20.197m。
- evaluation H_AB：NLL=8.625127，5%覆盖=0.568345，均距=17.856m，P90=55.792m。
- evaluation 5%四模式：{'both': 71, 'grid_only': 25, 'AB_only': 8, 'neither': 35}。

H_AB只是固定D-9..D-1近期AB活动参照，不是纯AB神经消融。grid还使用CD历史和采动条件，因此任何差异都不能单归因于高能前兆或采动。后期为反复查看的历史评价，不是独立盲测；B0较高覆盖事实未被否认。无自动推广或后续实验授权。

计划哈希：`ca6c289769829891eac9da60e17b32a362580da77a4cba31fffcf6fb128cba36`。旧热点目录已知图件清单失配仅记录，未刷新或覆盖旧SHA。
