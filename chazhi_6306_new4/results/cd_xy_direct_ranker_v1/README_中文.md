# 共享CD直接XY排序单候选

状态：`completed_and_stopped`；唯一seed42，best epoch=15，optimizer steps=658。

- validation S: NLL=8.8284, 5%覆盖=0.556
- validation B0: NLL=9.1419, 5%覆盖=0.583
- validation H_AB: NLL=8.8292, 5%覆盖=0.556
- validation H_CD: NLL=9.3969, 5%覆盖=0.611
- evaluation S: NLL=8.6214, 5%覆盖=0.626
- evaluation B0: NLL=8.4021, 5%覆盖=0.755
- evaluation H_AB: NLL=8.6251, 5%覆盖=0.568
- evaluation H_CD: NLL=8.4725, 5%覆盖=0.748

双期一致成功判定：False。单seed且后期为回顾评价，不证明AB或采动因果贡献；未启动后续实验。
