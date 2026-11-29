import cv2
import os
import glob
import numpy as np

# 全局变量
crop_region = None
drawing = False
start_point = None
end_point = None
original_img = None
zoom_scale = 1.0
offset_x = 0  # 平移偏移量
offset_y = 0
panning = False  # 是否正在拖动视图
pan_start = None
window_name = "选择裁剪区域 - 滚轮缩放，右键拖动平移，左键选择区域"


def select_roi_callback(event, x, y, flags, param):
    """鼠标回调函数"""
    global crop_region, drawing, start_point, end_point
    global zoom_scale, offset_x, offset_y, panning, pan_start
    
    # 鼠标滚轮缩放
    if event == cv2.EVENT_MOUSEWHEEL:
        old_scale = zoom_scale
        if flags > 0:  # 向上滚动，放大
            zoom_scale *= 1.2
        else:  # 向下滚动，缩小
            zoom_scale /= 1.2
        
        zoom_scale = max(0.5, min(zoom_scale, 20.0))
        
        # 以鼠标位置为中心缩放
        scale_ratio = zoom_scale / old_scale
        offset_x = x - (x - offset_x) * scale_ratio
        offset_y = y - (y - offset_y) * scale_ratio
        
        print(f"缩放: {zoom_scale:.2f}x")
        return
    
    # 右键拖动平移视图
    if event == cv2.EVENT_RBUTTONDOWN:
        panning = True
        pan_start = (x, y)
        return
    
    elif event == cv2.EVENT_RBUTTONUP:
        panning = False
        return
    
    elif event == cv2.EVENT_MOUSEMOVE and panning:
        dx = x - pan_start[0]
        dy = y - pan_start[1]
        offset_x += dx
        offset_y += dy
        pan_start = (x, y)
        return
    
    # 左键选择裁剪区域
    # 将屏幕坐标转换为原始图像坐标
    orig_x = int((x - offset_x) / zoom_scale)
    orig_y = int((y - offset_y) / zoom_scale)
    
    img_h, img_w = original_img.shape[:2]
    orig_x = max(0, min(orig_x, img_w - 1))
    orig_y = max(0, min(orig_y, img_h - 1))
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (orig_x, orig_y)
        end_point = start_point
    
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            end_point = (orig_x, orig_y)
    
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_point = (orig_x, orig_y)
        
        x1, x2 = min(start_point[0], end_point[0]), max(start_point[0], end_point[0])
        y1, y2 = min(start_point[1], end_point[1]), max(start_point[1], end_point[1])
        
        crop_region = (x1, y1, x2, y2)
        print(f"裁剪区域: ({x1}, {y1}) -> ({x2}, {y2}), 尺寸: {x2-x1}x{y2-y1}")


def select_crop_region(image_path):
    """让用户在图像上选择裁剪区域"""
    global crop_region, original_img, zoom_scale, offset_x, offset_y
    global start_point, end_point, drawing, panning
    
    # 重置
    crop_region = None
    start_point = None
    end_point = None
    zoom_scale = 1.0
    offset_x = 0
    offset_y = 0
    drawing = False
    panning = False
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图像: {image_path}")
        return None
    
    original_img = img
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, select_roi_callback)
    
    print("操作说明:")
    print("  鼠标滚轮: 缩放图像")
    print("  右键拖动: 平移视图")
    print("  左键拖动: 选择裁剪区域")
    print("  Enter: 确认选择")
    print("  ESC: 取消")
    
    try:
        while True:
            # 创建显示画布
            canvas = np.zeros((600, 800, 3), dtype=np.uint8)
            canvas_h, canvas_w = canvas.shape[:2]
            
            # 缩放图像
            scaled_w = int(original_img.shape[1] * zoom_scale)
            scaled_h = int(original_img.shape[0] * zoom_scale)
            scaled_img = cv2.resize(original_img, (scaled_w, scaled_h))
            
            # 计算显示区域
            x1 = max(0, -int(offset_x))
            y1 = max(0, -int(offset_y))
            x2 = min(scaled_w, -int(offset_x) + canvas_w)
            y2 = min(scaled_h, -int(offset_y) + canvas_h)
            
            cx1 = max(0, int(offset_x))
            cy1 = max(0, int(offset_y))
            cx2 = cx1 + (x2 - x1)
            cy2 = cy1 + (y2 - y1)
            
            # 将图像贴到画布上
            if x2 > x1 and y2 > y1:
                canvas[cy1:cy2, cx1:cx2] = scaled_img[y1:y2, x1:x2]
            
            # 绘制选择框
            if start_point and end_point:
                # 转换为显示坐标
                p1 = (int(start_point[0] * zoom_scale + offset_x),
                      int(start_point[1] * zoom_scale + offset_y))
                p2 = (int(end_point[0] * zoom_scale + offset_x),
                      int(end_point[1] * zoom_scale + offset_y))
                
                cv2.rectangle(canvas, p1, p2, (0, 255, 0), 2)
                
                # 显示尺寸
                w = abs(end_point[0] - start_point[0])
                h = abs(end_point[1] - start_point[1])
                text = f"{w}x{h}"
                cv2.putText(canvas, text, (p1[0], p1[1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # 显示缩放信息
            info_text = f"Zoom: {zoom_scale:.2f}x"
            cv2.putText(canvas, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow(window_name, canvas)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 13:  # Enter
                if crop_region:
                    cv2.destroyAllWindows()
                    return crop_region
                else:
                    print("请先选择一个区域")
            
            elif key == 27:  # ESC
                cv2.destroyAllWindows()
                return None
    
    except KeyboardInterrupt:
        print("\n操作被用户中断")
        cv2.destroyAllWindows()
        return None
    except Exception as e:
        print(f"\n发生错误: {e}")
        cv2.destroyAllWindows()
        return None


def crop_image(image_path, crop_region, output_dir):
    """根据裁剪区域裁剪图像并保存"""
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法读取图像: {image_path}")
        return False
    
    x1, y1, x2, y2 = crop_region
    cropped_img = img[y1:y2, x1:x2]
    
    filename = os.path.basename(image_path)
    output_path = os.path.join(output_dir, filename)
    
    cv2.imwrite(output_path, cropped_img)
    return True


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(current_dir, "cropped")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出目录: {output_dir}")
    
    reference_image = os.path.join(current_dir, "frame_000.png")
    
    if not os.path.exists(reference_image):
        print(f"错误: 找不到参考图像 {reference_image}")
        return
    
    print(f"使用参考图像: {reference_image}")
    
    crop_region = select_crop_region(reference_image)
    
    if crop_region is None:
        print("未选择裁剪区域,操作取消")
        return
    
    print(f"\n确认的裁剪区域: {crop_region}")
    
    pattern = os.path.join(current_dir, "frame_*.png")
    image_files = sorted(glob.glob(pattern))
    
    print(f"\n找到 {len(image_files)} 个图像文件")
    print("开始批量裁剪...")
    
    success_count = 0
    for i, image_path in enumerate(image_files, 1):
        filename = os.path.basename(image_path)
        if crop_image(image_path, crop_region, output_dir):
            print(f"[{i}/{len(image_files)}] 已裁剪: {filename}")
            success_count += 1
        else:
            print(f"[{i}/{len(image_files)}] 失败: {filename}")
    
    print(f"\n裁剪完成！")
    print(f"成功: {success_count}/{len(image_files)}")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()