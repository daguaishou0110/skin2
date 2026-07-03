"""
将PNG分割掩码转换为YOLO格式的TXT标签文件
支持从分割掩码中提取边界框并转换为YOLO格式
"""

import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse


def mask_to_bbox(mask, min_area=10):
    """
    从分割掩码中提取边界框
    
    Args:
        mask: 掩码图像 (numpy array)，可以是二值图、灰度图或彩色图
        min_area: 最小区域面积，小于此面积的目标将被忽略
    
    Returns:
        list: 边界框列表，每个边界框为 [x_min, y_min, x_max, y_max]
    """
    # 确保掩码是二值图像
    if len(mask.shape) == 3:
        # 如果是彩色图像，转换为灰度图
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_gray = mask.copy()
    
    # 二值化处理
    # 如果掩码不是标准的0-255二值图，需要进行阈值处理
    # 有些掩码可能使用0（背景）和255（前景），有些可能使用其他值
    if mask_gray.max() > 1:
        # 标准图像格式（0-255）
        # 使用自适应阈值，处理非纯二值图
        _, binary = cv2.threshold(mask_gray, 1, 255, cv2.THRESH_BINARY)
    else:
        # 归一化格式（0-1），转换为0-255
        binary = (mask_gray * 255).astype(np.uint8)
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    h, w = mask_gray.shape[:2]
    
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        
        # 获取边界框
        x, y, w_box, h_box = cv2.boundingRect(contour)
        x_min = x
        y_min = y
        x_max = x + w_box
        y_max = y + h_box
        
        # 确保坐标在图像范围内
        x_min = max(0, min(x_min, w))
        y_min = max(0, min(y_min, h))
        x_max = max(0, min(x_max, w))
        y_max = max(0, min(y_max, h))
        
        # 确保边界框有效（宽度和高度都大于0）
        if x_max > x_min and y_max > y_min:
            bboxes.append([x_min, y_min, x_max, y_max])
    
    return bboxes


def bbox_to_yolo(bbox, img_width, img_height, class_id=0):
    """
    将边界框转换为YOLO格式
    
    Args:
        bbox: 边界框 [x_min, y_min, x_max, y_max]
        img_width: 图像宽度
        img_height: 图像高度
        class_id: 类别ID
    
    Returns:
        str: YOLO格式的标签行 "class_id x_center y_center width height"
    """
    x_min, y_min, x_max, y_max = bbox
    
    # 转换为中心点坐标和宽高（归一化）
    x_center = (x_min + x_max) / 2.0 / img_width
    y_center = (y_min + y_max) / 2.0 / img_height
    width = (x_max - x_min) / img_width
    height = (y_max - y_min) / img_height
    
    # 确保值在[0, 1]范围内
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))
    
    return f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"


def convert_mask_to_yolo(
    data_dir,
    label_dir,
    output_label_dir,
    class_id=0,
    min_area=10,
    image_extensions=None
):
    """
    将PNG分割掩码转换为YOLO格式的TXT标签
    
    Args:
        data_dir: 图像目录路径
        label_dir: PNG标签目录路径
        output_label_dir: 输出TXT标签目录路径
        class_id: 类别ID（默认0）
        min_area: 最小区域面积
        image_extensions: 图像文件扩展名列表
    """
    data_dir = Path(data_dir)
    label_dir = Path(label_dir)
    output_label_dir = Path(output_label_dir)
    
    # 创建输出目录
    output_label_dir.mkdir(parents=True, exist_ok=True)
    
    # 默认图像扩展名（只使用小写，Windows文件系统大小写不敏感）
    if image_extensions is None:
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    # 获取所有图像文件（使用集合去重，因为Windows文件系统大小写不敏感）
    image_files_set = set()
    for ext in image_extensions:
        # 同时尝试小写和大写扩展名（以防文件系统大小写敏感）
        files_lower = list(data_dir.glob(f'*{ext.lower()}'))
        files_upper = list(data_dir.glob(f'*{ext.upper()}'))
        # 使用文件的实际路径（转换为小写）作为键来去重
        for file in files_lower + files_upper:
            # 使用文件的绝对路径（标准化）来去重
            image_files_set.add(file.resolve())
    
    # 转换回Path对象列表并排序
    image_files = sorted(list(image_files_set))
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 统计信息
    total_converted = 0
    total_objects = 0
    skipped_files = 0
    empty_files = 0
    
    # 处理每个图像文件
    for img_file in tqdm(image_files, desc="转换标签"):
        # 查找对应的PNG标签文件
        # 尝试多种可能的文件名匹配方式
        label_file = None
        img_stem = img_file.stem  # 图像文件名（不含扩展名）
        
        # 支持的标签文件命名格式：
        # 1. {图像名}.png
        # 2. {图像名}_segmentation.png (ISIC数据集格式)
        # 3. {图像名}_mask.png
        # 4. {图像名}_label.png
        possible_names = [
            label_dir / (img_stem + '.png'),
            label_dir / (img_stem + '.PNG'),
            label_dir / (img_stem + '_segmentation.png'),
            label_dir / (img_stem + '_segmentation.PNG'),
            label_dir / (img_stem + '_mask.png'),
            label_dir / (img_stem + '_mask.PNG'),
            label_dir / (img_stem + '_label.png'),
            label_dir / (img_stem + '_label.PNG'),
            label_dir / img_file.name.replace(img_file.suffix, '.png'),
        ]
        
        for possible_name in possible_names:
            if possible_name.exists():
                label_file = possible_name
                break
        
        if label_file is None:
            # 如果直接匹配失败，尝试反向查找：从标签文件名提取图像名
            # 例如：ISIC_0024306_segmentation.png -> ISIC_0024306.jpg
            label_candidates = list(label_dir.glob(f'{img_stem}*.png')) + \
                             list(label_dir.glob(f'{img_stem}*.PNG'))
            if label_candidates:
                label_file = label_candidates[0]
        
        if label_file is None:
            skipped_files += 1
            if skipped_files <= 5:  # 只显示前5个警告，避免输出过多
                print(f"警告: 图像 {img_file.name} 没有找到对应的标签文件")
            continue
        
        # 读取掩码图像
        try:
            # 尝试以灰度图读取
            mask = cv2.imread(str(label_file), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                # 如果失败，尝试以彩色图读取
                mask_color = cv2.imread(str(label_file), cv2.IMREAD_COLOR)
                if mask_color is None:
                    if skipped_files < 5:
                        print(f"警告: 无法读取标签文件 {label_file.name}，跳过")
                    skipped_files += 1
                    continue
                else:
                    # 将彩色图转换为灰度图
                    mask = cv2.cvtColor(mask_color, cv2.COLOR_BGR2GRAY)
            
            # 读取原始图像以获取尺寸（如果掩码尺寸不匹配）
            img = cv2.imread(str(img_file))
            if img is not None:
                img_height, img_width = img.shape[:2]
                # 如果掩码尺寸与图像尺寸不同，调整掩码尺寸
                if mask.shape[0] != img_height or mask.shape[1] != img_width:
                    mask = cv2.resize(mask, (img_width, img_height), interpolation=cv2.INTER_NEAREST)
            else:
                img_height, img_width = mask.shape
            
            # 从掩码中提取边界框
            bboxes = mask_to_bbox(mask, min_area=min_area)
            
            # 生成YOLO格式的标签文件
            output_label_file = output_label_dir / (img_file.stem + '.txt')
            with open(output_label_file, 'w', encoding='utf-8') as f:
                if len(bboxes) == 0:
                    # 如果没有检测到目标，创建空文件
                    empty_files += 1
                else:
                    for bbox in bboxes:
                        yolo_line = bbox_to_yolo(bbox, img_width, img_height, class_id)
                        f.write(yolo_line + '\n')
                        total_objects += 1
            
            total_converted += 1
            
        except Exception as e:
            print(f"错误: 处理文件 {img_file.name} 时出错: {e}")
            skipped_files += 1
            continue
    
    # 打印统计信息
    print("\n" + "=" * 50)
    print("转换完成!")
    print("=" * 50)
    print(f"找到图像文件: {len(image_files)} 个")
    print(f"成功转换: {total_converted} 个文件")
    print(f"检测到的目标总数: {total_objects} 个")
    if total_converted > 0:
        print(f"平均每个图像的目标数: {total_objects / total_converted:.2f}")
    print(f"空标签文件: {empty_files} 个（无检测到目标）")
    print(f"跳过文件: {skipped_files} 个（未找到匹配的标签文件）")
    print(f"输出目录: {output_label_dir}")
    if skipped_files > 0 and skipped_files <= len(image_files) * 0.1:
        print(f"\n提示: 有 {skipped_files} 个文件被跳过，可能是因为标签文件命名不匹配")
    elif skipped_files == len(image_files):
        print(f"\n错误: 所有文件都被跳过！请检查：")
        print(f"  1. 标签文件命名格式是否正确（支持：图像名.png 或 图像名_segmentation.png）")
        print(f"  2. 标签文件路径是否正确：{label_dir}")
        print(f"  3. 图像文件路径是否正确：{data_dir}")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description='将PNG分割掩码转换为YOLO格式的TXT标签')
    parser.add_argument('--data_dir', type=str, default='dataset/data_skin',
                       help='图像目录路径 (默认: dataset/data_skin)')
    parser.add_argument('--label_dir', type=str, default='dataset/label_skin',
                       help='PNG标签目录路径 (默认: dataset/label_skin)')
    parser.add_argument('--output_dir', type=str, default='dataset/labels_skin_yolo',
                       help='输出TXT标签目录路径 (默认: dataset/labels_skin_yolo)')
    parser.add_argument('--class_id', type=int, default=0,
                       help='类别ID (默认: 0)')
    parser.add_argument('--min_area', type=int, default=10,
                       help='最小区域面积，小于此面积的目标将被忽略 (默认: 10)')
    
    args = parser.parse_args()
    
    # 执行转换
    convert_mask_to_yolo(
        data_dir=args.data_dir,
        label_dir=args.label_dir,
        output_label_dir=args.output_dir,
        class_id=args.class_id,
        min_area=args.min_area
    )


if __name__ == '__main__':
    main()

