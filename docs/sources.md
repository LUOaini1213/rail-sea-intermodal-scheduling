# 数据和参数的出处（查看日期 2026-12-27）

## 用到的公开数字

| 数字 | 出处 | 说明 |
|---|---|---|
| 时速 120 公里中欧班列最大编组 55 辆、牵引质量 3000 吨 | https://www.gov.cn/yaowen/liebiao/202506/content_7027138.htm （新华社，2025-06-10） | 打开原文核对过。这是最大值，不是每列都这么长；这里拿来当所有列车的上限 |
| 电动正面吊每小时约用电 33 千瓦时 | https://eeca.govt.nz/insights/case-studies-and-articles/electric-machines-stack-up-for-reliance-transport | 新西兰一家堆场的案例，打开原文核对过。每小时 12 次是假设，折成每次 2.75 千瓦时 |
| 电动场内集卡平均每小时用电 15.2 千瓦时 | SAE 论文 2022-01-0699（长滩港示范）https://ncst.ucdavis.edu/research-product/performance-and-activity-characteristics-zero-emission-battery-electric-cargo | 只见到搜索结果里的摘要，原文打不开，没有核对。每小时 10 公里是假设，折成每公里 1.52 千瓦时 |

## 找过但没有用的

| 数据 | 没用的原因 |
|---|---|
| 铁路集装箱场实时管理数据集（IEEE DataPort，doi 10.21227/bb48-ts98） | 标着 CC BY 4.0，但下载要订阅账号 |
| 港口作业合成算例集，含列车编组（IEEE DataPort） | 同上，要订阅账号 |
| 海铁联运班列的公开时刻表 | 没有找到带发车时刻和编组的正式公开表 |
| 中国铁路集装箱运价表 | 没有找到能核对的现行官方表，所以运费写成假设 |
| 起重机每次作业 6 千瓦时（ABB 文章，2010） | 核对原文后发现说的是岸边起重机，不是堆场设备 |

所以算例全部是合成的，只有上面三个数字来自公开资料。

## 求解器

- HiGHS（highspy 1.16.1，MIT 许可）。
- OR-Tools 9.15 的 CP-SAT（Apache-2.0 许可）。
- COPT 9.0.1（coptpy，免许可证的小规模模式，最多 2000 个变量和 2000 条约束）。随包没有找到许可协议全文，官方文档页也没有写能不能公开发布性能对比，所以这里只写“最优值是否一致”，不写任何时间对比。COPT 版权归 Cardinal Operations, LLC。
