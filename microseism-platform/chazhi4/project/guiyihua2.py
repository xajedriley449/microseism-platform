show=False,  # 重要：批处理不弹窗
		)
		out_png = os.path.join(daily_dir, f"{d}.png")
		fig.savefig(out_png, dpi=150, bbox_inches="tight", pad_inches=0)  # 确保没有缝隙
		image_paths.append(out_png)
		# 释放内存
		import matplotlib.pyplot as plt
		plt.close(fig)

	print(f"每日图像已输出到: {daily_dir}，共 {len(image_paths)} 张。")

	# 按日期顺序纵向拼接并可视化
	if image_paths:
		# 归一化微震能量
		all_energy = []
		for path in image_paths:
			df = pd.read_csv(path)  # 假设每个图像对应的CSV文件
			all_energy.extend(df['e'].tolist())  # 收集所有能量值

		# 全局Min-Max归一化
		all_energy = np.array(all_energy)
		e_min, e_max = np.min(all_energy), np.max(all_energy)
		normalized_images = []

		for path in image_paths:
			df = pd.read_csv(path)
			df['e'] = (df['e'] - e_min) / (e_max - e_min)  # 归一化
			# 生成图像
			fig, ax = plt.subplots(figsize=(10, 6))
			ax.scatter(df['t'], df['e'], s=1, color='blue')
			ax.axis('off')  # 不显示坐标轴
			out_png = os.path.join(daily_dir, 'tx', f"{d}.png")
			fig.savefig(out_png, dpi=150, bbox_inches="tight", pad_inches=0)
			normalized_images.append(out_png)
			plt.close(fig)

		# 拼接tx图像
		if normalized_images:
			concat_path = os.path.join(daily_dir, "tx", "daily_concat.png")
			long_img = concat_images_vertical(sorted(normalized_images), out_path=concat_path)
			print(f"已生成长图: {concat_path}")

		# 重复以上步骤为ty和tz
		# ... (省略ty和tz的处理逻辑，类似于tx)

		# 可视化ty和tz的拼接图像
		# ... (省略ty和tz的可视化逻辑)

	# 释放内存
	import matplotlib.pyplot as plt
	plt.close(fig)