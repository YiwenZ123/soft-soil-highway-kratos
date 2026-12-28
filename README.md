# 深厚软基高速公路地基处理 · 三方案复算

[下载定稿计算包 ZIP](https://github.com/YiwenZ123/soft-soil-highway-kratos/archive/refs/tags/v1.0.0.zip)　·　[工后沉降分项表](calculation/三方案工后沉降复核.csv)　·　[手算与 Kratos 同点对照表](calculation/三方案手算与Kratos同点复核.csv)

本仓库对应课程设计精简稿。三种方案采用相同的通车时间和沉降限值，分别验算。模型输入由 Python 脚本定义，网格在运行时生成。预存的结果可直接检查，重新求解时仅使用代码与空白网页模板。

## 先对照报告表 5.1

路基顶宽 36 m，填高 6 m，坡比 1∶2。软土厚 20 m，下伏基岩。施工 2 年，第 24 个月末通车，路顶车辆均布荷载 10 kPa。先在同一点计算第 144 月末与第 24 月通车前的位移差，再确定路面范围内的控制值。工后十年路面沉降限值为 100 mm。

| 方案 | 分层手算或自编整板（mm） | Kratos 复核折算至路面（mm） | 控制值（mm） | 余量（mm） | 运营地基滑弧 Fs |
|---|---:|---:|---:|---:|---:|
| 一　排水板真空联合预压与轻质填筑 | 93.92 | 98.72 | **98.72** | 1.28 | 1.561 |
| 二　水泥搅拌桩复合地基 | 79.74 | 68.16 | **79.74** | 20.26 | 2.556 |
| 三　嵌岩桩与全宽承载板 | 56.77 | 56.77 | **56.77** | 43.23 | 1.558 |

表中已计入各方案适用的长期变形和预留。方案三的第一列用自编整板解，板端厚壳解高约 0.00154 mm，两者保留两位小数后相同。稳定系数由条分法计算。课程设计采用假定路段参数，结果不能直接用于施工。

## 如何复算

下载并解压 ZIP，在含有本文件的目录打开终端。下文用 `python` 表示 Python 3，macOS 和 Linux 可按环境改用 `python3`，Windows 可用 `py`。

### 1. 只用 Python 核算手算公式

```sh
python -X utf8 hand_checks.py
```

[独立手算脚本](hand_checks.py) 只使用标准库。复算天然地基沉降、排水时间、20 层逐日固结、搅拌桩 29 级分层叠加、承载力与加筋、群桩及板带变形、冲切和沉降余量。控制弧分项力及有限元读数采用已注明的给定值。这一步不运行有限元。

### 2. 从归档数据复核

```sh
python -m pip install numpy
python -X utf8 verify.py
```

[复核脚本](verify.py) 在临时目录读取分层、时程、滑弧、位移和孔压数据，重新生成两张汇总表，对照仓库基准。加 `--verbose` 可查看未舍入读数和施工速率。通过时末行显示“复核通过”，失败时程序返回非零状态。核对前无需安装 Kratos、CAD 或 LaTeX。

### 3. 重新运行三方案和 Kratos

请使用能安装 Kratos 10.4.0 对应模块的 64 位 Python 环境，建议先创建独立虚拟环境。

```sh
python -m venv .venv
```

- macOS 或 Linux 激活命令为 `source .venv/bin/activate`。
- Windows 命令提示符使用 `.venv\Scripts\activate.bat`。

```sh
python -m pip install -r requirements.txt
python -X utf8 rebuild.py
```

[完整流程](rebuild.py) 在新的 `runs/rebuild-*/` 目录中运行。每步的指令和日志保存在 `step-*.log`。结果写入该目录下的 `calculation/`，最后自动核对归档。原始结果保持不变。若需同时重绘中文图件，用 `python -X utf8 rebuild.py --charts`。中文出图需有可用的中文字体，或能通过 `kpsewhich` 找到 FandolHei-Regular.otf。普通复算无需中文字体。

实际验证环境见 [tested-versions.txt](tested-versions.txt)。Python 3.14.7、macOS arm64、Kratos 10.4.0。不同平台的 Kratos 安装包及动态库可用性有差异。若 Apple Silicon 环境报告缺少 libgomp、libstdc++ 或 libgcc_s，请先配置对应 GCC 运行库。压缩包不含解释器与第三方二进制环境。请保留 Python 断言，不使用 `-O`。

## 按报告章节查文件

| 章节 | 计算入口与参数 | 结果 |
|---|---|---|
| 第 1 章 共同条件 | [断面、荷载和分层](calculation/foundation.py) · [土体参数与单元](calculation/biot/geo.py) | [天然地基时程](calculation/biot/natural.csv) · [三案施工期曲线](figures/equal_time.pdf) |
| 第 2 章 排水板 | [真空与堆载历程](calculation/equal/vacuum.py) · [分层计算](calculation/equal/vac_hand.py) · [稳定](calculation/equal/vac_stability.py) | [分层表](calculation/equal/vac_layers.csv) · [固结时程](calculation/equal/vac_time.csv) · [云图](figures/vac_maps.pdf) |
| 第 3 章 搅拌桩 | [1.50 m 桩网与 29 级荷载](calculation/choices/mix_final.py) · [二维求解](calculation/choices/verify_fe.py) | [荷载与孔压分项](calculation/choices/mix_final_pulses.csv) · [固结时程](calculation/choices/fe_mix_final.csv) · [云图](figures/mix_final.pdf) |
| 第 4 章 桩板 | [群桩与板带](calculation/hand/check.py) · [厚壳及实体](calculation/kratos/solve.py) · [桩土接触与固结](calculation/biot/coupled.py) | [桩反力](calculation/kratos/forces.csv) · [结构汇总](calculation/kratos/summary.csv) · [接触时程](calculation/biot/base.csv) · [云图](figures/kratos_maps.pdf) |
| 第 5 章 三案核对 | [分项合计、施工速率、稳定和同点复核](calculation/equal/check.py) | [路面沉降](calculation/三方案工后沉降复核.csv) · [同点对照](calculation/三方案手算与Kratos同点复核.csv) |

## 读数说明

- 离线查看时，在解压目录中用浏览器打开 `calculation/choices/viewer.html`（方案一、二）或 `calculation/biot/viewer.html`（天然地基、方案三）。网页对显示数据做了压缩，精确数值用 CSV 和 NPZ 核对。
- 方案一、二中，`month=24, jump=0` 表示通车前，`jump=1` 表示立即施加车载后。方案三接触模型对应 `stage=end` 和 `stage=after`。位移向下为正，沉降用 mm，超孔压用 kPa。
- 方案一在目标真空下持荷 285 天，其中足量联合预压 211 天。三个二维工况取大并向上进位至 29.33 mm。地基增量乘 1.2 后另计次固结、岩体与填体等项。1.28 mm 的余量取决于假定的真空传递、再压缩模量及长期变形。
- 方案二按 `mix_final.py` 的桩距 1.50 m、十年模量保持率 0.80 计算。分层手算与相同边界的侧限柱是同条件校验。实际二维断面允许侧移，两种方法的工后增量有差异。
- 方案三核对跨中时取坐标 (1.5, 1.5) m，板端控制点取 (1.5, 0) m。二维接触模型的 7.33 mm 与不利拖曳下厚壳板端的 28.27 mm 属于不同工况，不相加。可在 ParaView 打开 `calculation/kratos/solid25.vtk`，选择顶面和 `post_mm` 查看工后位移。
- 复算入口按定稿工况调用各模型。模型中保留的其他工况函数不参与三案控制值。基准断言只适用于本组输入。修改参数时应在独立副本中相应调整验算判据和对照值。
