from datetime import datetime
import sys
import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models  # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
from tensorflow.keras.applications import MobileNetV2, ResNet50, EfficientNetB0  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore
from tensorflow.keras.models import Model  # type: ignore
from sklearn.utils.class_weight import compute_class_weight
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QFileDialog, QProgressBar, QTextEdit, QSizePolicy
)
from PyQt5.QtCore import QThread, pyqtSignal
import matplotlib

matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score
import cv2
import seaborn as sns


class ImprovedFlowerClassifier:

    def __init__(self, data_dir='../flower_photos', img_size=(224, 224), batch_size=32):
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.class_names = sorted(os.listdir(data_dir))
        self.class_indices = {cls: idx for idx, cls in enumerate(self.class_names)}
        self.model = None
        self.base_model = None
        self.history = None
        self.class_weights = None
        self.model_name = "MobileNetV2"  # 此项可选选项有 ["MobileNetV2", "EfficientNetB0", "ResNet50"]，目前只有第一个支持热力图

    def _load_datasets(self, test_ratio=0.2, validation_ratio=0.2):
        val_split_on_remaining = validation_ratio / (1.0-test_ratio)

        test_datagen = ImageDataGenerator(rescale=1. / 255, validation_split=test_ratio)

        self.test_gen = test_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )

        train_val_datagen = ImageDataGenerator(
            rescale=1. / 255,
            rotation_range=40,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=val_split_on_remaining,
            brightness_range=[0.5, 1.5],
            channel_shift_range=50.0,
        )

        self.train_gen = train_val_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )

        self.val_gen = train_val_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )

        labels = self.train_gen.classes
        self.class_weights = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
        self.class_weights = {i: w for i, w in enumerate(self.class_weights)}

        with open('class_indices.json', 'w') as f:
            json.dump(self.train_gen.class_indices, f)

    def build_model(self):
        # 创建并保存基础模型
        if self.model_name == "MobileNetV2":
            self.base_model = MobileNetV2(
                input_shape=self.img_size + (3,),
                include_top=False,
                weights='imagenet',
                name='base_model'  # 添加明确的命名
            )

            # 构建模型结构
            inputs = tf.keras.Input(shape=self.img_size + (3,))
            x = self.base_model(inputs)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(256, activation='relu')(x)
            outputs = layers.Dense(len(self.class_names), activation='softmax')(x)

            self.model = models.Model(inputs, outputs)
            self.model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy')

        elif self.model_name == "EfficientNetB0":
            self.base_model = EfficientNetB0(
                input_shape=self.img_size + (3,), include_top=False, weights='imagenet', name='base_model'
            )

            inputs = tf.keras.Input(shape=self.img_size + (3,))
            x = self.base_model(inputs)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(256, activation='relu')(x)
            outputs = layers.Dense(len(self.class_names), activation='softmax')(x)

            self.model = models.Model(inputs, outputs)
            self.model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy')

        elif self.model_name == "ResNet50":
            self.base_model = ResNet50(
                input_shape=self.img_size + (3,), include_top=False, weights='imagenet', pooling=None, name='base_model'
            )

            inputs = tf.keras.Input(shape=self.img_size + (3,))
            x = self.base_model(inputs)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dropout(0.5)(x)
            x = layers.Dense(256, activation='relu')(x)
            outputs = layers.Dense(len(self.class_names), activation='softmax')(x)

            self.model = models.Model(inputs, outputs)
            self.model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy')

        else:
            raise TypeError(self.model_name)

    def load_model(self, path=None):
        if path is None:
            path = f"{self.model_name}_flower_classifier.keras"

        if not os.path.exists(path):
            raise FileNotFoundError(f"模型文件 {path} 不存在")

        self.model = models.load_model(path)

        try:
            self.base_model = self.model.get_layer('base_model')
        except ValueError:
            raise RuntimeError("加载的模型不包含基础模型层")

        # 加载类别信息
        with open('class_indices.json') as f:
            self.class_indices = json.load(f)
        self.class_names = list(self.class_indices.keys())

    def save_model(self, path=None):
        """保存完整模型（自动生成默认路径）"""
        if path is None:
            path = f"{self.model_name}_flower_classifier.keras"  # 动态生成文件名

        self.model.save(path)
        print(f"模型已保存至 {os.path.abspath(path)}")

    def predict_image(self, img_path):
        """执行图像预测"""
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"图像文件不存在: {img_path}")

        try:
            img = tf.keras.utils.load_img(img_path, target_size=self.img_size)
            img_array = tf.keras.utils.img_to_array(img) / 255.0
            img_array = tf.expand_dims(img_array, 0)

            pred = self.model.predict(img_array)
            return {
                'predicted_class': self.class_names[np.argmax(pred)],
                'confidence': float(np.max(pred)),
                'class_probabilities': {
                    cls: float(prob) for cls, prob in zip(self.class_names, pred[0])
                }
            }
        except Exception as e:
            raise RuntimeError(f"预测失败: {str(e)}")

    def evaluate_model(self):
        results = self.model.evaluate(self.test_gen)
        metrics = dict(zip(self.model.metrics_names, results))
        print("\n评估报告：")
        for name, value in metrics.items():
            print(f"- {name:11}: {value:.4f}")

    def detailed_evaluation(self):
        """返回包含详细评估指标的字典"""
        if not hasattr(self, 'val_gen') or self.val_gen is None:
            self._load_datasets(test_size=0.2)

        # 获取基础指标
        metrics = dict()

        # 获取真实标签和预测结果
        y_true = self.test_gen.classes
        result = self.model.predict(self.test_gen)
        y_pred = np.argmax(result, axis=1)

        # 计算基础指标
        test_accuracy = np.sum(y_pred == y_true) / len(y_true)
        test_precision = precision_score(y_true, y_pred, average='macro')
        test_recall = recall_score(y_true, y_pred, average='macro')

        # 计算类别准确率
        class_acc = {}
        for class_name, class_idx in self.class_indices.items():
            mask = (y_true == class_idx)
            class_acc[class_name] = np.mean(y_pred[mask] == class_idx) if np.sum(mask) > 0 else 0.0

        # 收集错误样本信息
        error_mask = (y_pred != y_true)
        error_indices = np.where(error_mask)[0]

        # 准备反向类别映射
        class_indices_inverse = {v: k for k, v in self.class_indices.items()}
        top_errors = []

        # 下面这段代码用于输出错误置信度最高的错误样本
        # if len(error_indices) > 0:
        #     # 获取错误样本的置信度（预测类别的概率）
        #     error_confidences = result[error_indices].max(axis=1)

        #     # 按置信度降序排序并取前3
        #     sorted_indices = np.argsort(-error_confidences)
        #     top_error_indices = error_indices[sorted_indices]

        #     # 收集样本信息
        #     for idx in top_error_indices:
        #         true_class = class_indices_inverse[y_true[idx]]
        #         pred_class = class_indices_inverse[y_pred[idx]]
        #         confidence = result[idx][y_pred[idx]]

        #         top_errors.append({
        #             "filepath": self.test_gen.filenames[idx],
        #             "true_class": true_class,
        #             "predicted_class": pred_class,
        #             "confidence": float(confidence)
        #         })
        # top_errors = top_errors[:100]
        # print(top_errors)

        metrics.update({
            'accuracy': test_accuracy,
            'precision': test_precision,
            'recall': test_recall,
            'class_accuracy': class_acc
        })

        # 计算混淆矩阵
        self.confusion_matrix = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(self.class_indices)).numpy()

        return metrics

    def plot_confusion_matrix(self, conf_matrix, class_names):
        plt.figure(figsize=(10, 8))
        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.show()


class TrainThread(QThread):
    update_signal = pyqtSignal(str)
    finished_signal = pyqtSignal()

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def run(self):
        self.classifier._load_datasets()
        self.classifier.build_model()
        self.classifier.model.fit(
            self.classifier.train_gen,
            epochs=10,
            validation_data=self.classifier.val_gen,
            callbacks=[self.KerasCallback(self.update_signal)],
            class_weight=self.classifier.class_weights
        )
        self.classifier.save_model()
        self.finished_signal.emit()

    class KerasCallback(tf.keras.callbacks.Callback):

        def __init__(self, signal):
            super().__init__()
            self.signal = signal

        def on_epoch_end(self, epoch, logs=None):
            msg = (f"Epoch {epoch+1} - "
                   f"loss: {logs['loss']:.4f} "
                   f"val_loss: {logs['val_loss']:.4f}")
            self.signal.emit(msg)


class EvalThread(QThread):
    update_signal = pyqtSignal(str)
    result_signal = pyqtSignal(dict)
    finished = pyqtSignal()

    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def run(self):
        try:
            if not hasattr(self.classifier, 'val_gen') or self.classifier.val_gen is None:
                self.classifier._load_datasets(test_size=0.2)

            metrics = self.classifier.detailed_evaluation()
            self.result_signal.emit(metrics)

            self.update_signal.emit("✅ Evaluation completed successfully")
            self.finished.emit()

        except Exception as e:
            self.update_signal.emit(f"❌ Evaluation failed: {str(e)}")
            self.finished.emit()


class FlowerClassifierGUI(QMainWindow):

    def __init__(self):
        super().__init__()
        self.classifier = ImprovedFlowerClassifier()
        self.initUI()
        self.current_figure = None

        self.show_heatmap = False
        self.heatmap_superimposed_img = None
        self.last_prediction = None

    def initUI(self):
        self.setWindowTitle("Flower Classifier Pro")
        self.setGeometry(300, 300, 1200, 800)

        # 主控件
        main_widget = QWidget()
        layout = QVBoxLayout()

        # 可视化区域
        self.viz_layout = QHBoxLayout()

        # 左面板（图像/图表）
        left_panel = QVBoxLayout()
        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_panel.addWidget(self.canvas)

        # 右面板（控制）
        right_panel = QVBoxLayout()

        # 控制按钮组
        control_group = QVBoxLayout()
        self.btn_load = QPushButton("📷 Load Image")
        self.btn_train = QPushButton("⚙ Train Model")
        self.btn_predict = QPushButton("🔍 Predict")
        self.btn_evaluate = QPushButton("📊 Evaluate Model")
        buttons = [self.btn_load, self.btn_train, self.btn_predict, self.btn_evaluate]

        for btn in buttons:
            btn.setStyleSheet(
                """
                QPushButton {
                    padding: 12px;
                    font-size: 14px;
                    min-width: 150px;
                    margin: 5px;
                    border-radius: 5px;
                }
                QPushButton:hover {
                    background-color: #e0e0e0;
                }
            """
            )
            control_group.addWidget(btn)

        # 进度和日志
        self.progress = QProgressBar()
        self.progress.setStyleSheet("QProgressBar::chunk { background-color: #4CAF50; }")

        self.log_area = QTextEdit()
        self.log_area.setStyleSheet(
            """
            QTextEdit {
                background-color: #f5f5f5;
                border: 1px solid #ddd;
                padding: 10px;
                font-family: Consolas;
            }
        """
        )

        # 组装右面板
        right_panel.addLayout(control_group)
        right_panel.addWidget(self.progress)
        right_panel.addWidget(self.log_area)
        right_panel.setStretch(0, 2)
        right_panel.setStretch(1, 1)
        right_panel.setStretch(2, 3)

        # 组装主布局
        self.viz_layout.addLayout(left_panel, 60)
        self.viz_layout.addLayout(right_panel, 40)
        layout.addLayout(self.viz_layout)

        main_widget.setLayout(layout)
        self.setCentralWidget(main_widget)

        # 信号连接
        self.btn_load.clicked.connect(self.load_image)
        self.btn_train.clicked.connect(self.start_training)
        self.btn_predict.clicked.connect(self.predict)
        self.btn_evaluate.clicked.connect(self.evaluate_model)
        self.btn_predict.setEnabled(False)
        self.btn_evaluate.setEnabled(False)
        # 添加热力图按钮
        self.btn_heatmap = QPushButton("🔥 Toggle Heatmap")
        self.btn_heatmap.setStyleSheet(
            """
            QPushButton {
                padding: 12px;
                font-size: 14px;
                min-width: 150px;
                margin: 5px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
        """
        )
        self.btn_heatmap.setEnabled(False)
        control_group.addWidget(self.btn_heatmap)

        # 连接信号
        self.btn_heatmap.clicked.connect(self.toggle_heatmap)

        # 初始模型检查
        self.check_pretrained_model()

    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log_area.append(f"[{timestamp}] {message}")

    def load_image(self):
        self.clear_plot()
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Image Files (*.jpg *.jpeg *.png *.bmp)")

        if path:
            try:
                self.current_image = path
                self.show_image()
                self.log(f"📤 Loaded image: {os.path.basename(path)}")
            except Exception as e:
                self.log(f"❌ Image load error: {str(e)}")

    def show_image(self):
        """更新后的图像显示方法"""
        try:
            self.figure.clear()
            ax = self.figure.add_subplot(111)

            # 检查热力图状态
            if self.show_heatmap and self.heatmap_superimposed_img is not None:
                img = self.heatmap_superimposed_img
            else:
                img = plt.imread(self.current_image)

            ax.imshow(img)
            ax.axis('off')

            # 显示预测结果（如果存在）
            if self.last_prediction:
                text = f"Prediction: {self.last_prediction['predicted_class']}\nConfidence: {self.last_prediction['confidence']*100:.1f}%"
                ax.text(
                    0.5,
                    -0.1,
                    text,
                    transform=ax.transAxes,
                    ha='center',
                    va='top',
                    fontsize=12,
                    bbox=dict(facecolor='white', alpha=0.8)
                )

            self.canvas.draw()
        except Exception as e:
            self.log(f"❌ Image display error: {str(e)}")

    def check_pretrained_model(self):
        try:
            self.classifier = ImprovedFlowerClassifier()
            self.classifier.load_model()
            self.classifier._load_datasets(test_size=0.2)

            self.btn_predict.setEnabled(True)
            self.btn_evaluate.setEnabled(True)
            # self.btn_heatmap.setEnabled(True)  # 启用热力图按钮
            self.log("✅ Pretrained model loaded with attention support")
        except Exception as e:
            self.log(f"⚠️ Model loading failed: {str(e)}")

    def start_training(self):
        self.btn_train.setEnabled(False)
        self.progress.setRange(0, 0)

        self.train_thread = TrainThread(self.classifier)
        self.train_thread.update_signal.connect(self.log)
        self.train_thread.finished_signal.connect(self.training_finished)
        self.train_thread.start()

    def training_finished(self):
        self.btn_train.setEnabled(True)
        self.progress.setRange(0, 1)
        self.check_pretrained_model()

    def toggle_heatmap(self):
        """切换热力图显示状态"""
        self.show_heatmap = not self.show_heatmap
        if hasattr(self, 'current_image'):
            self.show_image()
        self.log(f"热力图状态：{'显示' if self.show_heatmap else '隐藏'}")

    def predict(self):
        if not hasattr(self, 'current_image'):
            self.log("⚠️ Please load an image first")
            return

        try:
            self.clear_plot()
            result = self.classifier.predict_image(self.current_image)

            # 选择相同空间分辨率的层组合
            target_conv_layer = self.classifier.base_model.get_layer('block_7_expand')
            target_depthwise_layer = self.classifier.base_model.get_layer('block_7_depthwise')

            # 构建可视化模型
            vis_model = Model(
                inputs=self.classifier.base_model.input, outputs=[target_conv_layer.output, target_depthwise_layer.output]
            )

            # 预处理图像
            img = tf.keras.utils.load_img(self.current_image, target_size=(224, 224))
            img_array = tf.keras.utils.img_to_array(img)
            img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
            img_array = np.expand_dims(img_array, axis=0)

            # 获取特征图
            expand_output, depthwise_output = vis_model.predict(img_array)
            expand_features = expand_output.squeeze()  # (28,28,192)
            depthwise_features = depthwise_output.squeeze()  # (28,28,192)

            # 计算空间注意力权重
            spatial_weights = np.mean(depthwise_features, axis=-1, keepdims=True)  # (28,28,1)
            weighted_feature = np.sum(expand_features * spatial_weights, axis=-1)  # (28,28)

            # 生成热力图
            original_img = plt.imread(self.current_image)
            h, w = original_img.shape[0], original_img.shape[1]
            heatmap = cv2.resize(weighted_feature, (w, h))

            # 归一化处理
            heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
            heatmap = 1.0 - heatmap  # 反转颜色方向
            heatmap = (heatmap * 255).astype(np.uint8)

            # 应用颜色映射
            heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

            # 叠加到原图
            original_img_array = cv2.cvtColor((original_img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            superimposed_img = cv2.addWeighted(original_img_array, 0.5, heatmap_colored, 0.5, 0)
            self.heatmap_superimposed_img = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)

            # 显示结果
            self.figure.clear()
            ax = self.figure.add_subplot(111)

            if self.show_heatmap:
                ax.imshow(self.heatmap_superimposed_img)
            else:
                ax.imshow(original_img)

            ax.axis('off')

            # 添加预测标注
            text = f"Prediction: {result['predicted_class']}\nConfidence: {result['confidence']*100:.1f}%"
            ax.text(
                0.5,
                -0.1,
                text,
                transform=ax.transAxes,
                ha='center',
                va='top',
                fontsize=12,
                bbox=dict(facecolor='white', alpha=0.8)
            )

            self.canvas.draw()
            self.log(f"🔍 Prediction: {result['predicted_class']} ({result['confidence']*100:.1f}%)")
            self.btn_heatmap.setEnabled(True)
            self.last_prediction = result
        except Exception as e:
            self.log(f"❌ Prediction error: {str(e)}")

    def evaluate_model(self):
        self.btn_evaluate.setEnabled(False)
        self.progress.setRange(0, 0)  # 设置为不确定模式
        self.clear_plot()
        self.log("⏳ Starting evaluation process...")

        self.eval_thread = EvalThread(self.classifier)
        self.eval_thread.update_signal.connect(self.log)
        self.eval_thread.result_signal.connect(self._handle_eval_results)
        self.eval_thread.finished.connect(self._finalize_evaluation)
        self.eval_thread.start()

    def _handle_eval_progress(self, value):
        """处理进度更新"""
        self.progress.setValue(value)
        if value >= 80:
            self.log("📊 Preparing visualization...")

    def _handle_eval_results(self, metrics):
        """完整的结果处理方法"""
        try:
            self.figure.clear()

            # 创建可视化图表
            ax1 = self.figure.add_subplot(121)
            ax2 = self.figure.add_subplot(122)

            # 整体指标可视化
            main_metrics = {'Accuracy': metrics['accuracy'], 'Precision': metrics['precision'], 'Recall': metrics['recall']}
            colors = ['#4CAF50', '#2196F3', '#FF9800']
            bars = ax1.bar(main_metrics.keys(), main_metrics.values(), color=colors)
            ax1.set_title('Model Performance Metrics')
            ax1.set_ylim(0, 1)
            ax1.grid(axis='y', linestyle='--')

            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2., height, f'{height:.2%}', ha='center', va='bottom')

            # 类别准确率可视化
            class_acc = metrics['class_accuracy']
            classes = list(class_acc.keys())
            accuracies = [class_acc[cls] for cls in classes]
            colors = plt.cm.viridis(np.linspace(0, 1, len(classes)))

            bars = ax2.barh(classes, accuracies, color=colors)
            ax2.set_title('Class-wise Accuracy')
            ax2.set_xlim(0, 1)
            ax2.grid(axis='x', linestyle='--')

            # 添加数值标签
            for bar, acc in zip(bars, accuracies):
                width = bar.get_width()
                ax2.text(width + 0.02, bar.get_y() + bar.get_height() / 2., f'{acc:.2%}', va='center')

            # 调整布局
            self.figure.tight_layout()

            # 尺寸微调，以便美观
            ax1.set_aspect('3.3')
            ax2.set_aspect('0.2')

            self.canvas.draw()

        except Exception as e:
            self.log(f"❌ Visualization error: {str(e)}")
            self.clear_plot()

    def _finalize_evaluation(self):
        self.btn_evaluate.setEnabled(True)
        self.progress.setRange(0, 1)  # 恢复为确定模式
        self.progress.setValue(0)
        self.eval_thread.deleteLater()
        del self.eval_thread

    def clear_plot(self):
        self.figure.clear()
        self.canvas.draw()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FlowerClassifierGUI()
    window.show()
    sys.exit(app.exec_())
