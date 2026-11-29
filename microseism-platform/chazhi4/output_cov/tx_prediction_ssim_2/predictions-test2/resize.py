from PIL import Image
import os
import glob

def resize_images(directory, target_size=(256, 256)):
    """
    调整所有frame_xxx.png图片的分辨率到256*256
    
    参数:
        directory: 图片所在目录
        target_size: 目标分辨率，默认为(256, 256)
    """
    # 获取当前目录下所有符合frame_xxx.png格式的图片
    pattern = os.path.join(directory, "frame_*.png")
    image_files = glob.glob(pattern)
    
    if not image_files:
        print(f"在 {directory} 目录下未找到符合 frame_*.png 格式的图片")
        return
    
    print(f"找到 {len(image_files)} 张图片需要调整")
    
    # 遍历所有图片并调整大小
    for i, image_path in enumerate(image_files, 1):
        try:
            # 打开图片
            img = Image.open(image_path)
            
            # 调整大小
            img_resized = img.resize(target_size, Image.LANCZOS)
            
            # 保存图片（覆盖原图片）
            img_resized.save(image_path)
            
            print(f"[{i}/{len(image_files)}] 已调整: {os.path.basename(image_path)} -> {target_size}")
            
        except Exception as e:
            print(f"处理 {os.path.basename(image_path)} 时出错: {e}")
    
    print("所有图片调整完成！")

if __name__ == "__main__":
    # 使用当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 调整图片大小
    resize_images(current_dir, target_size=(256, 256))
