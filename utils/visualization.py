"""
可视化功能模块

实现训练过程的可视化功能，包括损失曲线、学习率曲线和混淆矩阵热力图。

需求: 14.3, 14.4, 14.5
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Dict, Any, Tuple
from matplotlib.figure import Figure
from matplotlib import cm, colors
from matplotlib.ticker import FuncFormatter, MaxNLocator


class TrainingVisualizer:
    """
    训练可视化器
    
    功能:
        1. 生成损失曲线图（训练损失 vs 验证损失）
        2. 生成学习率变化曲线图
        3. 生成混淆矩阵热力图
    
    参数:
        save_dir (str): 图表保存目录
        dpi (int): 图像分辨率
        style (str): Matplotlib 样式
    
    需求: 14.3, 14.4, 14.5
    """
    
    def __init__(
        self,
        save_dir: str = 'results',
        dpi: int = 300,
        style: str = 'seaborn-v0_8-darkgrid',
        geo_info: Optional[Dict[str, Any]] = None
    ):
        """
        初始化可视化器
        
        参数:
            save_dir: 图表保存目录
            dpi: 图像分辨率
            style: Matplotlib 样式
        """
        self.save_dir = save_dir
        self.dpi = dpi
        self.geo_info = geo_info or {}
        
        # 创建保存目录
        os.makedirs(save_dir, exist_ok=True)
        
        # 设置 Matplotlib 样式
        try:
            plt.style.use(style)
        except:
            # 如果样式不可用，使用默认样式
            plt.style.use('default')
        
        # 设置中文字体支持
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

    def _get_geo_extent_and_labels(self, shape_2d: Tuple[int, int]):
        height, width = int(shape_2d[0]), int(shape_2d[1])
        transform_obj = self.geo_info.get('transform_obj', None)
        crs_obj = self.geo_info.get('crs_obj', None)
        crs_text = self.geo_info.get('crs', None)
        if transform_obj is None:
            return None, '列坐标', '行坐标', False

        cols = np.array([0.0, float(width), 0.0, float(width)], dtype=np.float64)
        rows = np.array([0.0, 0.0, float(height), float(height)], dtype=np.float64)
        xs = np.asarray(transform_obj.a * cols + transform_obj.b * rows + transform_obj.c, dtype=np.float64)
        ys = np.asarray(transform_obj.d * cols + transform_obj.e * rows + transform_obj.f, dtype=np.float64)

        if crs_obj is not None or crs_text:
            try:
                import rasterio
                from rasterio.warp import transform as crs_transform
                src_crs = crs_obj if crs_obj is not None else rasterio.crs.CRS.from_string(str(crs_text))
                if src_crs is not None and str(src_crs).upper() not in ['EPSG:4326', 'OGC:CRS84']:
                    lon, lat = crs_transform(src_crs, 'EPSG:4326', xs.tolist(), ys.tolist())
                    xs = np.asarray(lon, dtype=np.float64)
                    ys = np.asarray(lat, dtype=np.float64)
                    return [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())], '经度', '纬度', True
                if src_crs is not None and str(src_crs).upper() in ['EPSG:4326', 'OGC:CRS84']:
                    return [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())], '经度', '纬度', True
            except Exception:
                pass

        if crs_text:
            return [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())], f'X ({crs_text})', f'Y ({crs_text})', False
        return [float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())], 'X', 'Y', False

    def _to_dms_text(self, value: float, is_lon: bool) -> str:
        v = float(value)
        hemi = 'E' if is_lon else 'N'
        if is_lon and v < 0:
            hemi = 'W'
        if (not is_lon) and v < 0:
            hemi = 'S'
        av = abs(v)
        deg = int(np.floor(av))
        minutes_raw = (av - deg) * 60.0
        minute = int(np.floor(minutes_raw))
        sec = (minutes_raw - minute) * 60.0
        if sec >= 59.95:
            sec = 0.0
            minute += 1
        if minute >= 60:
            minute = 0
            deg += 1
        return f"{deg}°{minute:02d}′{sec:04.1f}″{hemi}"

    def _to_decimal_degree_text(self, value: float, is_lon: bool) -> str:
        v = float(value)
        hemi = 'E' if is_lon else 'N'
        if is_lon and v < 0:
            hemi = 'W'
        if (not is_lon) and v < 0:
            hemi = 'S'
        return f"{abs(v):.5f}°{hemi}"

    def _apply_geo_axis_format(self, ax, xlabel: str, ylabel: str, use_dms: bool):
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if not use_dms:
            return
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: self._to_decimal_degree_text(x, True)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: self._to_decimal_degree_text(y, False)))
        plt.setp(ax.get_xticklabels(), rotation=18, ha='right')
    
    def plot_loss_curves(
        self,
        train_losses: List[float],
        val_losses: List[float],
        save_name: str = 'loss_curves.png',
        title: str = '训练和验证损失曲线'
    ) -> Figure:
        """
        绘制损失曲线图
        
        参数:
            train_losses: 训练损失列表
            val_losses: 验证损失列表
            save_name: 保存文件名
            title: 图表标题
        
        返回:
            Figure: Matplotlib 图形对象
        
        需求: 14.3
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(train_losses) + 1)
        
        # 绘制训练损失
        ax.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2, marker='o', markersize=4)
        
        # 绘制验证损失
        ax.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2, marker='s', markersize=4)
        
        # 设置标签和标题
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('损失值 (Loss)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 添加图例
        ax.legend(loc='best', fontsize=10)
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        # 设置 x 轴为整数
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"损失曲线图已保存: {save_path}")
        
        return fig
    
    def plot_learning_rate_curve(
        self,
        learning_rates: List[float],
        save_name: str = 'learning_rate_curve.png',
        title: str = '学习率变化曲线'
    ) -> Figure:
        """
        绘制学习率变化曲线图
        
        参数:
            learning_rates: 学习率列表
            save_name: 保存文件名
            title: 图表标题
        
        返回:
            Figure: Matplotlib 图形对象
        
        需求: 14.4
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        epochs = range(1, len(learning_rates) + 1)
        
        # 绘制学习率曲线
        ax.plot(epochs, learning_rates, 'g-', label='学习率', linewidth=2, marker='o', markersize=4)
        
        # 设置标签和标题
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('学习率 (Learning Rate)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 添加图例
        ax.legend(loc='best', fontsize=10)
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        # 设置 x 轴为整数
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        
        # 使用科学计数法显示 y 轴
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"学习率曲线图已保存: {save_path}")
        
        return fig
    
    def plot_confusion_matrix(
        self,
        confusion_matrix: np.ndarray,
        class_names: Optional[List[str]] = None,
        save_name: str = 'confusion_matrix.png',
        title: str = '混淆矩阵',
        normalize: bool = False,
        cmap: str = 'Blues'
    ) -> Figure:
        """
        绘制混淆矩阵热力图
        
        参数:
            confusion_matrix: 混淆矩阵 (num_classes, num_classes)
            class_names: 类别名称列表
            save_name: 保存文件名
            title: 图表标题
            normalize: 是否归一化（按行归一化为百分比）
            cmap: 颜色映射
        
        返回:
            Figure: Matplotlib 图形对象
        
        需求: 14.5
        """
        # 归一化混淆矩阵
        if normalize:
            cm = confusion_matrix.astype('float')
            row_sums = cm.sum(axis=1, keepdims=True)
            # 避免除以零
            row_sums[row_sums == 0] = 1
            cm = cm / row_sums
            fmt = '.2%'
            vmax = 1.0
        else:
            cm = confusion_matrix
            fmt = 'd'
            vmax = None
        
        # 设置类别名称
        if class_names is None:
            num_classes = confusion_matrix.shape[0]
            class_names = [f'类别 {i}' for i in range(num_classes)]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制热力图
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True,
            square=True,
            linewidths=0.5,
            linecolor='gray',
            vmin=0,
            vmax=vmax,
            ax=ax
        )
        
        # 设置标签和标题
        ax.set_xlabel('预测类别', fontsize=12)
        ax.set_ylabel('真实类别', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 旋转 x 轴标签
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"混淆矩阵热力图已保存: {save_path}")
        
        return fig
    
    def plot_metrics_comparison(
        self,
        metrics_dict: Dict[str, List[float]],
        save_name: str = 'metrics_comparison.png',
        title: str = '评估指标对比'
    ) -> Figure:
        """
        绘制多个评估指标的对比图
        
        参数:
            metrics_dict: 指标字典，格式为 {指标名称: [epoch1_value, epoch2_value, ...]}
            save_name: 保存文件名
            title: 图表标题
        
        返回:
            Figure: Matplotlib 图形对象
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 获取 epoch 数
        first_metric = list(metrics_dict.values())[0]
        epochs = range(1, len(first_metric) + 1)
        
        # 绘制每个指标
        colors = ['b', 'r', 'g', 'orange', 'purple', 'brown']
        markers = ['o', 's', '^', 'D', 'v', 'p']
        
        for idx, (metric_name, values) in enumerate(metrics_dict.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]
            ax.plot(
                epochs,
                values,
                color=color,
                label=metric_name,
                linewidth=2,
                marker=marker,
                markersize=4
            )
        
        # 设置标签和标题
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('指标值', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # 添加图例
        ax.legend(loc='best', fontsize=10, ncol=2)
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        # 设置 x 轴为整数
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"指标对比图已保存: {save_path}")
        
        return fig
    
    def plot_class_performance(
        self,
        precision: np.ndarray,
        recall: np.ndarray,
        f1_scores: np.ndarray,
        class_names: Optional[List[str]] = None,
        save_name: str = 'class_performance.png',
        title: str = '各类别性能指标'
    ) -> Figure:
        """
        绘制各类别的性能指标柱状图
        
        参数:
            precision: 精确率数组
            recall: 召回率数组
            f1_scores: F1 分数数组
            class_names: 类别名称列表
            save_name: 保存文件名
            title: 图表标题
        
        返回:
            Figure: Matplotlib 图形对象
        """
        # 设置类别名称
        if class_names is None:
            num_classes = len(precision)
            class_names = [f'类别 {i}' for i in range(num_classes)]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # 设置柱状图位置
        x = np.arange(len(class_names))
        width = 0.25
        
        # 绘制柱状图
        ax.bar(x - width, precision, width, label='精确率 (Precision)', color='skyblue')
        ax.bar(x, recall, width, label='召回率 (Recall)', color='lightcoral')
        ax.bar(x + width, f1_scores, width, label='F1 分数', color='lightgreen')
        
        # 设置标签和标题
        ax.set_xlabel('类别', fontsize=12)
        ax.set_ylabel('分数', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=45, ha='right')
        
        # 添加图例
        ax.legend(loc='best', fontsize=10)
        
        # 添加网格
        ax.grid(True, alpha=0.3, axis='y')
        
        # 设置 y 轴范围
        ax.set_ylim([0, 1.1])
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图表
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"类别性能图已保存: {save_path}")
        
        return fig

    def plot_prediction_map(
        self,
        prediction_map: np.ndarray,
        class_names: Optional[List[str]] = None,
        save_name: str = 'prediction_map.png',
        title: str = '空间预测结果图'
    ) -> Figure:
        num_classes = int(np.nanmax(prediction_map)) + 1 if np.isfinite(prediction_map).any() else 4
        if class_names is None:
            class_names = [f'类别 {i}' for i in range(num_classes)]
        cmap = plt.get_cmap('tab10', len(class_names))
        fig, ax = plt.subplots(figsize=(12, 8))
        extent, xlabel, ylabel, use_dms = self._get_geo_extent_and_labels(prediction_map.shape[:2])
        if extent is not None:
            im = ax.imshow(prediction_map, cmap=cmap, vmin=0, vmax=len(class_names) - 1, origin='upper', extent=extent)
        else:
            im = ax.imshow(prediction_map, cmap=cmap, vmin=0, vmax=len(class_names) - 1)
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_ticks(np.arange(len(class_names)))
        cbar.set_ticklabels(class_names)
        ax.set_title(title, fontsize=14, fontweight='bold')
        self._apply_geo_axis_format(ax, xlabel, ylabel, use_dms)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"空间预测结果图已保存: {save_path}")
        return fig

    def plot_probability_heatmap(
        self,
        probability_map: np.ndarray,
        save_name: str = 'ore_probability_heatmap.png',
        title: str = '富矿置信度热力图'
    ) -> Figure:
        fig, ax = plt.subplots(figsize=(12, 8))
        extent, xlabel, ylabel, use_dms = self._get_geo_extent_and_labels(probability_map.shape[:2])
        if extent is not None:
            im = ax.imshow(probability_map, cmap='turbo', vmin=0, vmax=1, origin='upper', extent=extent)
        else:
            im = ax.imshow(probability_map, cmap='turbo', vmin=0, vmax=1)
        cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label('置信度 (概率)')
        ax.set_title(title, fontsize=14, fontweight='bold')
        self._apply_geo_axis_format(ax, xlabel, ylabel, use_dms)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"富矿置信度热力图已保存: {save_path}")
        return fig

    def plot_prediction_overlay(
        self,
        gray_image: np.ndarray,
        probability_map: np.ndarray,
        threshold: float = 0.6,
        save_name: str = 'target_overlay_map.png',
        title: str = '高置信度靶区叠加图'
    ) -> Figure:
        """
        绘制灰度底图+高亮靶区叠加图
        
        参数:
            gray_image: 原始影像单波段灰度图 (H, W) 或 (H, W, 1)
            probability_map: 预测的富矿概率图 (H, W)
            threshold: 判定为靶区的置信度阈值
        """
        gray = np.asarray(gray_image, dtype=np.float32)
        if gray.ndim == 3:
            if gray.shape[2] == 3:
                gray = np.mean(gray, axis=2)
            else:
                gray = np.squeeze(gray)
                
        gray_min = gray.min()
        gray_max = gray.max()
        if gray_max > gray_min:
            gray = (gray - gray_min) / (gray_max - gray_min)

        prob = np.asarray(probability_map, dtype=np.float32)
        target_mask = prob >= float(threshold)
        fig, ax = plt.subplots(figsize=(12, 8))
        extent, xlabel, ylabel, use_dms = self._get_geo_extent_and_labels(gray.shape[:2])

        if extent is not None:
            ax.imshow(gray, cmap='gray', origin='upper', extent=extent)
        else:
            ax.imshow(gray, cmap='gray')

        cmap = cm.get_cmap('turbo')
        norm = colors.Normalize(vmin=float(threshold), vmax=1.0)
        rgba = cmap(norm(np.clip(prob, float(threshold), 1.0)))
        hsv = colors.rgb_to_hsv(rgba[..., :3])
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.35 + 0.08, 0.0, 1.0)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.20 + 0.06, 0.0, 1.0)
        rgba[..., :3] = colors.hsv_to_rgb(hsv)
        alpha = (np.clip(prob, float(threshold), 1.0) - float(threshold)) / max(1e-6, 1.0 - float(threshold))
        alpha = 0.45 + 0.55 * alpha
        rgba[..., 3] = alpha * target_mask.astype(np.float32)

        if extent is not None:
            ax.imshow(rgba, origin='upper', extent=extent)
        else:
            ax.imshow(rgba)

        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
        cbar.set_label('高置信度富矿概率')
        ax.set_title(f'{title} (仅显示阈值 >= {threshold:.2f} 的暖色高置信区)', fontsize=14, fontweight='bold')
        self._apply_geo_axis_format(ax, xlabel, ylabel, use_dms)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"高置信度靶区叠加图已保存: {save_path}")
        return fig

    def plot_probability_histogram(
        self,
        background_probs: np.ndarray,
        target_probs: np.ndarray,
        save_name: str = 'gt_rich_vs_background_probability_histogram.png',
        title: str = 'GT富矿 vs 背景概率直方图'
    ) -> Figure:
        bg = np.asarray(background_probs, dtype=np.float32).reshape(-1)
        tg = np.asarray(target_probs, dtype=np.float32).reshape(-1)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(bg, bins=48, alpha=0.6, label='GT Background', color='#4C78A8', density=True, edgecolor='white', linewidth=0.6)
        ax.hist(tg, bins=48, alpha=0.6, label='GT Rich Ore', color='#F58518', density=True, edgecolor='white', linewidth=0.6)
        ax.set_xlabel('预测概率', fontsize=12)
        ax.set_ylabel('概率密度', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, alpha=0.22, linestyle='--', linewidth=0.8)
        ax.legend(loc='upper center', ncol=2, frameon=True, fontsize=10)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"概率分布直方图已保存: {save_path}")
        return fig

    def plot_threshold_recall_precision_curve(
        self,
        thresholds: np.ndarray,
        recalls: np.ndarray,
        precisions: np.ndarray,
        save_name: str = 'threshold_recall_precision_curve.png',
        title: str = '阈值-召回/精确率曲线'
    ) -> Figure:
        thr = np.asarray(thresholds, dtype=np.float32).reshape(-1)
        rec = np.asarray(recalls, dtype=np.float32).reshape(-1)
        pre = np.asarray(precisions, dtype=np.float32).reshape(-1)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(thr, rec, color='#E45756', label='Recall', linewidth=2.3)
        ax.plot(thr, pre, color='#54A24B', label='Precision', linewidth=2.3)
        ax.set_xlabel('概率阈值', fontsize=12)
        ax.set_ylabel('指标值', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.22, linestyle='--', linewidth=0.8)
        ax.legend(loc='lower left', frameon=True, fontsize=10)
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, save_name)
        plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
        print(f"阈值-召回/精确率曲线已保存: {save_path}")
        return fig
    
    def close_all(self):
        """关闭所有打开的图形"""
        plt.close('all')


def create_visualizer(
    save_dir: str = 'results',
    dpi: int = 300,
    style: str = 'seaborn-v0_8-darkgrid',
    geo_info: Optional[Dict[str, Any]] = None
) -> TrainingVisualizer:
    """
    创建训练可视化器的便捷函数
    
    参数:
        save_dir: 图表保存目录
        dpi: 图像分辨率
        style: Matplotlib 样式
    
    返回:
        TrainingVisualizer: 可视化器实例
    """
    return TrainingVisualizer(
        save_dir=save_dir,
        dpi=dpi,
        style=style,
        geo_info=geo_info
    )
