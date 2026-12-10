#总体架构比较
python experiments/exp01_overall_comparison.py \
  --data /path/to/reactor.npz --device auto
python experiments/visualize_exp01_overall_comparison.py

# BOC/EOC跨架构可视化
python experiments/exp02_visual_inspection.py \
  --data /path/to/reactor.npz \
  --experiment-dir results/exp01_overall_comparison
python experiments/visualize_exp02_visual_inspection.py

# EOC下的ACB消融
python experiments/exp03_ablation_acb.py \
  --data /path/to/reactor.npz --state EOC
python experiments/visualize_exp03_ablation_acb.py

# 控制棒瞬态数据上的GAB消融
python experiments/exp04_ablation_gab.py \
  --data /path/to/transient_reactor.npz --state EOC
python experiments/visualize_exp04_ablation_gab.py