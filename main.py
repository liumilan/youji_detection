import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import get_config
from data.data_generator import generate_dataset
from data import DataModule
from models.detection import YOLODetector, FasterRCNNDetector
from training.trainer import ExperimentRunner, TrainingConfig
from training.evaluator import ModelEvaluator, ComparisonEvaluator


def generate_synthetic_dataset():
    print("=" * 60)
    print("生成模拟数据集")
    print("=" * 60)
    
    cfg = get_config()
    
    dataset_dirs = generate_dataset(
        output_dir=cfg.dataset.data_dir,
        num_images=cfg.dataset.synthetic_data["num_images"],
        image_size=cfg.dataset.image_size,
        train_ratio=cfg.dataset.train_ratio,
        val_ratio=cfg.dataset.val_ratio,
        test_ratio=cfg.dataset.test_ratio,
        random_seed=42
    )
    
    print(f"\n数据集已生成:")
    print(f"  训练集: {dataset_dirs['train']}")
    print(f"  验证集: {dataset_dirs['val']}")
    print(f"  测试集: {dataset_dirs['test']}")
    
    return dataset_dirs


def run_experiments():
    print("=" * 60)
    print("运行对比实验")
    print("=" * 60)
    
    cfg = get_config()
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    
    print(f"\n使用设备: {device}")
    
    datamodule = DataModule(
        train_dir=cfg.dataset.train_dir,
        val_dir=cfg.dataset.val_dir,
        test_dir=cfg.dataset.test_dir,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        image_size=cfg.dataset.image_size
    )
    
    experiment_configs = [
        {
            "name": "yolo_v11_baseline",
            "model_type": "yolo",
            "use_shadow_removal": False,
            "epochs": cfg.training.epochs,
            "learning_rate": cfg.training.learning_rate,
            "batch_size": cfg.dataset.batch_size
        },
        {
            "name": "yolo_v11_with_shadow_removal",
            "model_type": "yolo",
            "use_shadow_removal": True,
            "shadow_method": "simple",
            "epochs": cfg.training.epochs,
            "learning_rate": cfg.training.learning_rate,
            "batch_size": cfg.dataset.batch_size
        },
        {
            "name": "faster_rcnn_baseline",
            "model_type": "faster_rcnn",
            "use_shadow_removal": False,
            "epochs": cfg.training.epochs,
            "learning_rate": cfg.training.learning_rate,
            "batch_size": cfg.dataset.batch_size
        },
        {
            "name": "faster_rcnn_with_shadow_removal",
            "model_type": "faster_rcnn",
            "use_shadow_removal": True,
            "shadow_method": "simple",
            "epochs": cfg.training.epochs,
            "learning_rate": cfg.training.learning_rate,
            "batch_size": cfg.dataset.batch_size
        }
    ]
    
    runner = ExperimentRunner(device=device)
    results = runner.run_experiments(
        datamodule=datamodule,
        experiment_configs=experiment_configs
    )
    
    print("\n" + "=" * 60)
    print("实验完成!")
    print("=" * 60)
    
    for exp_name, result in results.items():
        print(f"\n实验: {exp_name}")
        print(f"  最佳 mAP: {result.best_val_map:.4f} (第 {result.best_epoch} 轮)")
        print(f"  训练时间: {result.training_time/3600:.2f} 小时")
    
    return results


def evaluate_models():
    print("=" * 60)
    print("模型评估")
    print("=" * 60)
    
    cfg = get_config()
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    
    from data.dataset import OilLeakDataset
    
    test_dataset = OilLeakDataset(
        data_dir=cfg.dataset.test_dir,
        image_size=cfg.dataset.image_size
    )
    
    evaluator = ModelEvaluator(device=device)
    comparison_evaluator = ComparisonEvaluator(device=device)
    
    yolo_model = YOLODetector(
        num_classes=cfg.dataset.num_classes,
        class_names=cfg.dataset.classes,
        device=device
    )
    yolo_model.load_model(pretrained=True)
    
    yolo_result = evaluator.evaluate(
        model=yolo_model,
        dataset=test_dataset,
        use_shadow_removal=False,
        model_name="yolo_v11"
    )
    comparison_evaluator.add_result("yolo_v11", yolo_result)
    
    yolo_shadow_result = evaluator.evaluate(
        model=yolo_model,
        dataset=test_dataset,
        use_shadow_removal=True,
        shadow_method="simple",
        model_name="yolo_v11_shadow_removed"
    )
    comparison_evaluator.add_result("yolo_v11_shadow_removed", yolo_shadow_result)
    
    rcnn_model = FasterRCNNDetector(
        num_classes=cfg.dataset.num_classes,
        class_names=cfg.dataset.classes,
        device=device
    )
    rcnn_model.load_model(pretrained=True)
    
    rcnn_result = evaluator.evaluate(
        model=rcnn_model,
        dataset=test_dataset,
        use_shadow_removal=False,
        model_name="faster_rcnn"
    )
    comparison_evaluator.add_result("faster_rcnn", rcnn_result)
    
    comparison = comparison_evaluator.compare(
        output_dir=cfg.evaluation.plot_dir,
        class_names=cfg.dataset.classes
    )
    
    return comparison


def start_web_server():
    print("=" * 60)
    print("启动Web服务")
    print("=" * 60)
    
    from api.app import create_app
    
    app = create_app()
    
    cfg = get_config()
    
    print(f"\n服务地址: http://{cfg.api.host}:{cfg.api.port}")
    print(f"调试模式: {cfg.api.debug}")
    print("按 Ctrl+C 停止服务\n")
    
    app.run(
        host=cfg.api.host,
        port=cfg.api.port,
        debug=cfg.api.debug
    )


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="抽油机盘根管漏油检测系统",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--generate-data", "-g",
        action="store_true",
        help="生成模拟数据集"
    )
    
    parser.add_argument(
        "--train", "-t",
        action="store_true",
        help="训练模型并运行对比实验"
    )
    
    parser.add_argument(
        "--evaluate", "-e",
        action="store_true",
        help="评估已训练的模型"
    )
    
    parser.add_argument(
        "--server", "-s",
        action="store_true",
        help="启动Web可视化界面"
    )
    
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="执行所有步骤: 生成数据 -> 训练 -> 评估 -> 启动服务"
    )
    
    args = parser.parse_args()
    
    cfg = get_config()
    cfg.create_directories()
    
    print("\n" + "=" * 60)
    print("抽油机盘根管漏油检测系统")
    print("=" * 60)
    print(f"\n项目根目录: {cfg.project_root}")
    print(f"设备: {'CUDA' if __import__('torch').cuda.is_available() else 'CPU'}")
    
    if args.all:
        generate_synthetic_dataset()
        run_experiments()
        evaluate_models()
        start_web_server()
        return
    
    if args.generate_data:
        generate_synthetic_dataset()
    
    if args.train:
        run_experiments()
    
    if args.evaluate:
        evaluate_models()
    
    if args.server:
        start_web_server()
    
    if not any([args.generate_data, args.train, args.evaluate, args.server]):
        print("\n" + "=" * 60)
        print("使用说明")
        print("=" * 60)
        print("""
可用命令:

  1. 生成模拟数据集:
     python main.py --generate-data 或 -g

  2. 训练模型并运行对比实验:
     python main.py --train 或 -t

  3. 评估已训练的模型:
     python main.py --evaluate 或 -e

  4. 启动Web可视化界面:
     python main.py --server 或 -s

  5. 执行所有步骤:
     python main.py --all 或 -a

项目结构:
  config/          - 配置文件
  data/            - 数据生成和加载
  models/          - 模型定义
    detection/     - 目标检测模型 (YOLO, Faster-RCNN)
    shadow_removal/ - 去阴影模型 (DSC-Net)
  training/        - 训练和评估引擎
  api/             - Web后端服务
    templates/     - 前端界面
  utils/           - 工具函数
  outputs/         - 输出目录
    logs/          - 训练日志
    checkpoints/   - 模型检查点
    results/       - 评估结果
    plots/         - 可视化图表
        """)


if __name__ == "__main__":
    main()
