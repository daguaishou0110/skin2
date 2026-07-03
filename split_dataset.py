"""
数据集划分脚本
将数据集划分为训练集、验证集和测试集
"""

import os
import shutil
import random
import argparse
from pathlib import Path
from tqdm import tqdm


def split_dataset(
    data_dir='dataset/data',
    label_dir='dataset/labels',
    output_dir='dataset',
    train_ratio=0.7,
    val_ratio=0.2,
    test_ratio=0.1,
    seed=42,
    copy_files=True
):
    """
    划分数据集为训练集、验证集和测试集
    
    Args:
        data_dir: 图像目录路径
        label_dir: 标签目录路径
        output_dir: 输出根目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        seed: 随机种子
        copy_files: 是否复制文件（False表示移动文件）
    """
    # 验证比例
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"比例之和必须为1.0，当前为 {train_ratio + val_ratio + test_ratio}"
    
    # 设置随机种子
    random.seed(seed)
    
    # 转换为Path对象
    data_dir = Path(data_dir)
    label_dir = Path(label_dir)
    output_dir = Path(output_dir)
    
    # 检查输入目录
    if not data_dir.exists():
        raise ValueError(f"图像目录不存在: {data_dir}")
    if not label_dir.exists():
        raise ValueError(f"标签目录不存在: {label_dir}")
    
    # 创建输出目录结构
    train_data_dir = output_dir / 'train' / 'images'
    train_label_dir = output_dir / 'train' / 'labels'
    val_data_dir = output_dir / 'val' / 'images'
    val_label_dir = output_dir / 'val' / 'labels'
    test_data_dir = output_dir / 'test' / 'images'
    test_label_dir = output_dir / 'test' / 'labels'
    
    # 创建目录
    for dir_path in [train_data_dir, train_label_dir, val_data_dir, val_label_dir, 
                     test_data_dir, test_label_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有图像文件（使用集合去重，因为Windows文件系统大小写不敏感）
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files_set = set()
    for ext in image_extensions:
        # 同时尝试小写和大写扩展名（以防文件系统大小写敏感）
        files_lower = list(data_dir.glob(f'*{ext.lower()}'))
        files_upper = list(data_dir.glob(f'*{ext.upper()}'))
        # 使用文件的绝对路径（标准化）来去重
        for file in files_lower + files_upper:
            image_files_set.add(file.resolve())
    
    # 转换回Path对象列表并排序
    image_files = sorted(list(image_files_set))
    
    # 过滤出有对应标签的图像
    valid_image_files = []
    skipped_count = 0
    
    for img_file in image_files:
        # 尝试查找对应的标签文件（支持多种格式）
        label_file = None
        img_stem = img_file.stem  # 图像文件名（不含扩展名）
        
        # 支持的标签文件命名格式（按优先级排序）：
        # 1. {图像名}.txt (YOLO格式，最常用)
        # 2. {图像名}_segmentation.png (ISIC数据集格式)
        # 3. {图像名}.png (标准PNG格式)
        possible_names = [
            label_dir / (img_stem + '.txt'),           # YOLO格式
            label_dir / (img_stem + '_segmentation.png'),  # ISIC格式
            label_dir / (img_stem + '_segmentation.PNG'),
            label_dir / (img_stem + '.png'),           # 标准PNG
            label_dir / (img_stem + '.PNG'),
        ]
        
        for possible_label in possible_names:
            if possible_label.exists():
                label_file = possible_label
                break
        
        # 如果直接匹配失败，尝试模糊匹配（使用glob）
        if label_file is None:
            label_candidates = list(label_dir.glob(f'{img_stem}*.txt')) + \
                             list(label_dir.glob(f'{img_stem}*.png')) + \
                             list(label_dir.glob(f'{img_stem}*.PNG'))
            if label_candidates:
                label_file = label_candidates[0]
        
        if label_file is not None:
            valid_image_files.append(img_file)
        else:
            skipped_count += 1
            # 只显示前5个警告，避免输出过多
            if skipped_count <= 5:
                print(f"警告: 图像 {img_file.name} 没有找到对应的标签文件，跳过")
    
    # 打乱顺序
    random.shuffle(valid_image_files)
    
    total_images = len(valid_image_files)
    print(f"\n文件统计:")
    print(f"  图像文件总数: {len(image_files)} 个（去重后）")
    print(f"  有效图像-标签对: {total_images} 个")
    if skipped_count > 5:
        print(f"  跳过文件: {skipped_count} 个（未找到匹配的标签文件）")
    elif skipped_count > 0:
        print(f"  跳过文件: {skipped_count} 个")
    
    # 计算划分数量
    train_count = int(total_images * train_ratio)
    val_count = int(total_images * val_ratio)
    test_count = total_images - train_count - val_count
    
    print(f"划分比例: 训练集 {train_ratio*100:.1f}%, 验证集 {val_ratio*100:.1f}%, 测试集 {test_ratio*100:.1f}%")
    print(f"划分数量: 训练集 {train_count}, 验证集 {val_count}, 测试集 {test_count}")
    
    # 划分数据集
    train_files = valid_image_files[:train_count]
    val_files = valid_image_files[train_count:train_count + val_count]
    test_files = valid_image_files[train_count + val_count:]
    
    # 复制/移动文件
    operation = "复制" if copy_files else "移动"
    print(f"\n开始{operation}文件...")
    
    # 辅助函数：查找标签文件
    def find_label_file(img_file, label_dir):
        """查找对应的标签文件（支持TXT和PNG格式）"""
        label_extensions = ['.txt', '.png', '.PNG']
        for ext in label_extensions:
            label_file = label_dir / (img_file.stem + ext)
            if label_file.exists():
                return label_file
        return None
    
    # 训练集
    print(f"\n处理训练集 ({len(train_files)} 个文件)...")
    for img_file in tqdm(train_files, desc="训练集"):
        label_file = find_label_file(img_file, label_dir)
        if label_file is None:
            print(f"警告: 跳过 {img_file.name}，未找到标签文件")
            continue
        
        # 如果标签是PNG格式，转换为TXT（仅复制时）
        if label_file.suffix.lower() == '.png' and copy_files:
            # PNG标签需要先转换为YOLO格式（这里只是复制，转换需要在之前完成）
            # 输出文件名改为.txt
            output_label_name = img_file.stem + '.txt'
        else:
            output_label_name = label_file.name
        
        if copy_files:
            shutil.copy2(img_file, train_data_dir / img_file.name)
            shutil.copy2(label_file, train_label_dir / output_label_name)
        else:
            shutil.move(str(img_file), train_data_dir / img_file.name)
            # 如果移动PNG标签，保持原格式
            shutil.move(str(label_file), train_label_dir / label_file.name)
    
    # 验证集
    print(f"\n处理验证集 ({len(val_files)} 个文件)...")
    for img_file in tqdm(val_files, desc="验证集"):
        label_file = find_label_file(img_file, label_dir)
        if label_file is None:
            print(f"警告: 跳过 {img_file.name}，未找到标签文件")
            continue
        
        if label_file.suffix.lower() == '.png' and copy_files:
            output_label_name = img_file.stem + '.txt'
        else:
            output_label_name = label_file.name
        
        if copy_files:
            shutil.copy2(img_file, val_data_dir / img_file.name)
            shutil.copy2(label_file, val_label_dir / output_label_name)
        else:
            shutil.move(str(img_file), val_data_dir / img_file.name)
            shutil.move(str(label_file), val_label_dir / label_file.name)
    
    # 测试集
    print(f"\n处理测试集 ({len(test_files)} 个文件)...")
    for img_file in tqdm(test_files, desc="测试集"):
        label_file = find_label_file(img_file, label_dir)
        if label_file is None:
            print(f"警告: 跳过 {img_file.name}，未找到标签文件")
            continue
        
        if label_file.suffix.lower() == '.png' and copy_files:
            output_label_name = img_file.stem + '.txt'
        else:
            output_label_name = label_file.name
        
        if copy_files:
            shutil.copy2(img_file, test_data_dir / img_file.name)
            shutil.copy2(label_file, test_label_dir / output_label_name)
        else:
            shutil.move(str(img_file), test_data_dir / img_file.name)
            shutil.move(str(label_file), test_label_dir / label_file.name)
    
    # 复制classes.txt文件（如果存在）
    classes_file = label_dir.parent / 'classes.txt'
    if classes_file.exists():
        for split_dir in [train_label_dir, val_label_dir, test_label_dir]:
            shutil.copy2(classes_file, split_dir.parent / 'classes.txt')
        print(f"\n已复制 classes.txt 到各个数据集目录")
    
    # 生成数据集统计信息
    print("\n" + "=" * 50)
    print("数据集划分完成!")
    print("=" * 50)
    print(f"训练集: {len(train_files)} 个文件")
    print(f"验证集: {len(val_files)} 个文件")
    print(f"测试集: {len(test_files)} 个文件")
    print(f"\n输出目录结构:")
    print(f"  {output_dir}/")
    print(f"    train/")
    print(f"      images/  ({len(list(train_data_dir.glob('*')))} 个文件)")
    print(f"      labels/  ({len(list(train_label_dir.glob('*.txt')))} 个文件)")
    print(f"    val/")
    print(f"      images/  ({len(list(val_data_dir.glob('*')))} 个文件)")
    print(f"      labels/  ({len(list(val_label_dir.glob('*.txt')))} 个文件)")
    print(f"    test/")
    print(f"      images/  ({len(list(test_data_dir.glob('*')))} 个文件)")
    print(f"      labels/  ({len(list(test_label_dir.glob('*.txt')))} 个文件)")
    
    # 保存划分信息
    split_info_file = output_dir / 'split_info.txt'
    with open(split_info_file, 'w', encoding='utf-8') as f:
        f.write("数据集划分信息\n")
        f.write("=" * 50 + "\n")
        f.write(f"总文件数: {total_images}\n")
        f.write(f"训练集: {train_count} ({train_ratio*100:.1f}%)\n")
        f.write(f"验证集: {val_count} ({val_ratio*100:.1f}%)\n")
        f.write(f"测试集: {test_count} ({test_ratio*100:.1f}%)\n")
        f.write(f"随机种子: {seed}\n")
        f.write(f"操作类型: {'复制' if copy_files else '移动'}\n")
        f.write("\n训练集文件:\n")
        for img_file in train_files:
            f.write(f"  {img_file.name}\n")
        f.write("\n验证集文件:\n")
        for img_file in val_files:
            f.write(f"  {img_file.name}\n")
        f.write("\n测试集文件:\n")
        for img_file in test_files:
            f.write(f"  {img_file.name}\n")
    
    print(f"\n划分信息已保存到: {split_info_file}")


def main():
    parser = argparse.ArgumentParser(description='划分数据集为训练集、验证集和测试集')
    parser.add_argument('--data_dir', type=str, default='dataset/data', 
                       help='图像目录路径 (默认: dataset/data，新数据集使用: dataset/data_skin)')
    parser.add_argument('--label_dir', type=str, default='dataset/labels', 
                       help='标签目录路径 (默认: dataset/labels，新数据集使用: dataset/label_skin 或 dataset/labels_skin_yolo)')
    parser.add_argument('--output_dir', type=str, default='dataset', 
                       help='输出根目录 (默认: dataset)')
    parser.add_argument('--train_ratio', type=float, default=0.7, 
                       help='训练集比例 (默认: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.2, 
                       help='验证集比例 (默认: 0.2)')
    parser.add_argument('--test_ratio', type=float, default=0.1, 
                       help='测试集比例 (默认: 0.1)')
    parser.add_argument('--seed', type=int, default=42, 
                       help='随机种子 (默认: 42)')
    parser.add_argument('--move', action='store_true', 
                       help='移动文件而不是复制（默认: 复制）')
    parser.add_argument('--skin', action='store_true',
                       help='使用新数据集 (data_skin和label_skin)，自动设置路径')
    
    args = parser.parse_args()
    
    # 如果指定了--skin参数，自动设置新数据集路径
    if args.skin:
        args.data_dir = 'dataset/data_skin'
        # 优先使用转换后的YOLO标签，如果不存在则使用原始PNG标签
        yolo_label_dir = Path('dataset/labels_skin_yolo')
        if yolo_label_dir.exists() and any(yolo_label_dir.iterdir()):
            args.label_dir = 'dataset/labels_skin_yolo'
            print(f"使用转换后的YOLO标签目录: {args.label_dir}")
        else:
            args.label_dir = 'dataset/label_skin'
            print(f"使用原始PNG标签目录: {args.label_dir}")
            print("提示: PNG标签需要在划分前转换为YOLO格式，运行: python convert_mask_to_yolo.py")
    
    # 划分数据集
    split_dataset(
        data_dir=args.data_dir,
        label_dir=args.label_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        copy_files=not args.move
    )


if __name__ == '__main__':
    main()


