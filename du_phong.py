import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageFilter
import os
import cv2
import numpy as np
import threading

# --- SỬA LỖI IMPORT MOVIEPY ---
try:
    from moviepy.editor import VideoFileClip, AudioFileClip
except ImportError:
    try:
        from moviepy import VideoFileClip, AudioFileClip
    except ImportError:
        from moviepy.video.io.VideoFileClip import VideoFileClip
        from moviepy.audio.io.AudioFileClip import AudioFileClip

# Cần cài đặt 'ultralytics'
try:
    from ultralytics import YOLO
    import torch
except ImportError:
    messagebox.showerror("Lỗi", "Không tìm thấy thư viện 'ultralytics'. Vui lòng chạy 'pip install ultralytics'")
    exit()

# --- CẤU HÌNH CỐ ĐỊNH ---
MODEL_PATH = 'yolov8n-face-lindevs.pt'
OUTPUT_FOLDER = "video_results"
PROCESSED_FRAMES_CACHE = []
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'} 

# --- THIẾT LẬP THIẾT BỊ XỬ LÝ GLOBAL ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- 1. Tải Mô hình YOLO ---
yolo_model = None
def load_yolo_model():
    global yolo_model
    try:
        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("Lỗi", f"Không tìm thấy file mô hình '{MODEL_PATH}'.")
            return None
        
        model = YOLO(MODEL_PATH)
        yolo_model = model.to(DEVICE)
        print(f"✅ Đã tải mô hình YOLO thành công trên {DEVICE.upper()}.")
        return yolo_model
    except Exception as e:
        messagebox.showerror("Lỗi", f"Lỗi khởi tạo mô hình: {e}")
        return None

# --- 2. Hàm LÕI: Phát hiện & Làm mờ (Cập nhật thêm mode) ---
def process_and_blur_frame(frame_pil_original, blur_radius, padding_factor, blur_mode='gaussian'):
    """
    blur_mode: 'gaussian' hoặc 'bilateral'
    """
    results = yolo_model(frame_pil_original, conf=0.5, iou=0.5, verbose=False, device=DEVICE)
    frame_blurred_pil = frame_pil_original.copy()
    
    if results and results[0].boxes:
        for box in results[0].boxes:
            x1_orig, y1_orig, x2_orig, y2_orig = map(int, box.xyxy[0].tolist())
            
            width = x2_orig - x1_orig
            height = y2_orig - y1_orig
            
            pad_w = int(width * padding_factor)
            pad_h = int(height * padding_factor)
            
            x1 = max(0, x1_orig - pad_w)
            y1 = max(0, y1_orig - pad_h)
            x2 = min(frame_blurred_pil.width, x2_orig + pad_w)
            y2 = min(frame_blurred_pil.height, y2_orig + pad_h)

            if x2 > x1 and y2 > y1:
                face_roi = frame_blurred_pil.crop((x1, y1, x2, y2))
                
                # --- XỬ LÝ LÀM MỜ ---
                if blur_mode == 'gaussian':
                    # Gaussian Blur truyền thống của PIL
                    blurred_face = face_roi.filter(ImageFilter.GaussianBlur(radius=blur_radius))
                
                elif blur_mode == 'bilateral':
                    # Bilateral Filter dùng OpenCV
                    # Chuyển từ PIL sang Numpy (RGB)
                    face_np = np.array(face_roi)
                    
                    # Mapping tham số:
                    # d: Đường kính vùng lân cận pixel (chọn -1 để tính theo sigmaSpace)
                    # sigmaColor: Độ lớn của việc pha trộn màu (blur_radius * 2 để thấy rõ hiệu ứng)
                    # sigmaSpace: Độ lớn của việc pha trộn không gian (blur_radius)
                    sigma_color = float(blur_radius) * 2
                    sigma_space = float(blur_radius)
                    
                    # Lưu ý: Bilateral Filter khá nặng, có thể làm chậm nếu sigma quá lớn
                    blurred_np = cv2.bilateralFilter(face_np, d=-1, sigmaColor=sigma_color, sigmaSpace=sigma_space)
                    
                    # Chuyển ngược lại PIL
                    blurred_face = Image.fromarray(blurred_np)
                
                else:
                    blurred_face = face_roi # Không làm gì nếu sai mode

                frame_blurred_pil.paste(blurred_face, (x1, y1, x2, y2))
    
    return frame_blurred_pil

# --- 3A. Hàm xử lý VIDEO (Thread) ---
def process_video_and_create_video_thread(input_video_path, blur_radius_input, padding_factor_input, blur_mode, update_progress_callback, on_complete_callback):
    global PROCESSED_FRAMES_CACHE
    if not yolo_model:
        on_complete_callback(None)
        return
    
    try:
        BLUR_RADIUS = max(1, int(blur_radius_input))
        PADDING_FACTOR = max(-0.5, float(padding_factor_input))
        
        PROCESSED_FRAMES_CACHE.clear()
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            messagebox.showerror("Lỗi", "Không thể mở file video.")
            on_complete_callback(None)
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        
        while cap.isOpened():
            ret, frame_original_cv2 = cap.read()
            if not ret: break
                
            frame_count += 1
            frame_pil_original = Image.fromarray(cv2.cvtColor(frame_original_cv2, cv2.COLOR_BGR2RGB))
            
            # Truyền blur_mode vào hàm xử lý
            frame_blurred_pil = process_and_blur_frame(frame_pil_original, BLUR_RADIUS, PADDING_FACTOR, blur_mode)
            frame_blurred_cv2 = cv2.cvtColor(np.array(frame_blurred_pil), cv2.COLOR_RGB2BGR)
            
            PROCESSED_FRAMES_CACHE.append(frame_blurred_cv2)
            
            if frame_count % (max(1, total_frames // 20)) == 0 or frame_count == total_frames:
                progress_percent = (frame_count / total_frames) * 100
                update_progress_callback(progress_percent, f"Đang xử lý ({blur_mode}): {int(progress_percent)}%")

        cap.release()
        on_complete_callback(PROCESSED_FRAMES_CACHE)

    except Exception as e:
        messagebox.showerror("Lỗi", f"Lỗi xử lý video: {e}")
        on_complete_callback(None)

# --- 3B. Hàm xử lý THƯ MỤC ẢNH (Thread) ---
def process_images_thread(input_folder_path, blur_radius_input, padding_factor_input, blur_mode, update_progress_callback, on_complete_callback):
    global PROCESSED_FRAMES_CACHE
    if not yolo_model:
        on_complete_callback(None)
        return

    try:
        BLUR_RADIUS = max(1, int(blur_radius_input))
        PADDING_FACTOR = max(-0.5, float(padding_factor_input))
        
        PROCESSED_FRAMES_CACHE.clear()
        
        image_files = [f for f in os.listdir(input_folder_path) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS]
        image_files.sort() 
        
        total_files = len(image_files)
        if total_files == 0:
            messagebox.showwarning("Cảnh báo", "Thư mục không chứa file ảnh hợp lệ!")
            on_complete_callback(None)
            return

        print(f"Tìm thấy {total_files} ảnh trong thư mục.")
        target_size = None 

        for idx, filename in enumerate(image_files):
            img_path = os.path.join(input_folder_path, filename)
            
            stream = open(img_path, "rb")
            bytes = bytearray(stream.read())
            numpyarray = np.asarray(bytes, dtype=np.uint8)
            frame_original_cv2 = cv2.imdecode(numpyarray, cv2.IMREAD_UNCHANGED)
            stream.close()
            
            if frame_original_cv2 is None: continue

            frame_pil_original = Image.fromarray(cv2.cvtColor(frame_original_cv2, cv2.COLOR_BGR2RGB))
            
            if target_size is None:
                target_size = frame_pil_original.size
            else:
                if frame_pil_original.size != target_size:
                    frame_pil_original = frame_pil_original.resize(target_size, Image.LANCZOS)

            # Truyền blur_mode vào hàm xử lý
            frame_blurred_pil = process_and_blur_frame(frame_pil_original, BLUR_RADIUS, PADDING_FACTOR, blur_mode)
            
            frame_blurred_cv2 = cv2.cvtColor(np.array(frame_blurred_pil), cv2.COLOR_RGB2BGR)
            PROCESSED_FRAMES_CACHE.append(frame_blurred_cv2)
            
            if (idx + 1) % (max(1, total_files // 20)) == 0 or (idx + 1) == total_files:
                progress_percent = ((idx + 1) / total_files) * 100
                update_progress_callback(progress_percent, f"Đang xử lý Ảnh ({blur_mode}): {int(progress_percent)}%")

        on_complete_callback(PROCESSED_FRAMES_CACHE)

    except Exception as e:
        messagebox.showerror("Lỗi", f"Lỗi xử lý ảnh: {e}")
        on_complete_callback(None)

# --- 4. Giao diện Đẹp (Light Theme - 2 Buttons) ---
class FaceBlurApp:
    def __init__(self, master):
        self.master = master
        master.title("Ứng dụng Làm mờ Khuôn mặt và Ghi Video")
        master.geometry("1100x850") 
        
        self.bg_color = "#f0f2f5"
        self.panel_color = "#ffffff"
        self.text_color = "#333333"
        self.accent_color = "#007acc"
        self.secondary_text = "#666666"
        
        master.configure(bg=self.bg_color)
        
        self.style = ttk.Style()
        self.style.theme_use('clam') 
        self.style.configure("TFrame", background=self.bg_color)
        self.style.configure("Panel.TFrame", background=self.panel_color, relief="flat")
        self.style.configure("TLabel", background=self.panel_color, foreground=self.text_color, font=("Segoe UI", 10))
        self.style.configure("Header.TLabel", background=self.bg_color, foreground=self.accent_color, font=("Segoe UI", 18, "bold"))
        self.style.configure("Status.TLabel", background=self.panel_color, foreground=self.secondary_text, font=("Segoe UI", 9, "italic"))
        self.style.configure("TButton", font=("Segoe UI", 10, "bold"), background=self.accent_color, foreground="white", borderwidth=1, focuscolor="none")
        self.style.map("TButton", background=[("active", "#005fa3"), ("disabled", "#cccccc")], foreground=[("disabled", "#888888")]) 
        self.style.configure("Horizontal.TScale", background=self.panel_color, troughcolor="#e0e0e0", sliderthickness=15)

        self.current_input_path = None
        self.input_mode = None 
        self.video_player_thread = None
        self.stop_video_player = threading.Event()
        self.current_frame_cache = []
        
        self.create_widgets()
        threading.Thread(target=load_yolo_model, daemon=True).start()

    def create_widgets(self):
        header_frame = ttk.Frame(self.master, padding=(20, 15))
        header_frame.pack(fill=tk.X)
        lbl_title = ttk.Label(header_frame, text="HỆ THỐNG LÀM MỜ KHUÔN MẶT TỰ ĐỘNG", style="Header.TLabel")
        lbl_title.pack(side=tk.LEFT)

        control_panel_border = tk.Frame(self.master, bg="#d1d1d1", padx=1, pady=1)
        control_panel_border.pack(fill=tk.X, padx=20, pady=(0, 20))
        
        control_panel = ttk.Frame(control_panel_border, style="Panel.TFrame", padding=20)
        control_panel.pack(fill=tk.BOTH)
        
        control_panel.columnconfigure(1, weight=1)
        control_panel.columnconfigure(3, weight=1)

        # --- Hàng 1: Nguồn Dữ liệu ---
        ttk.Label(control_panel, text="📁 Nguồn Dữ liệu:", font=("Segoe UI", 10, "bold")).grid(row=0, column=0, sticky="w", pady=10)
        self.lbl_filename = ttk.Label(control_panel, text="Chưa chọn dữ liệu...", foreground=self.secondary_text)
        self.lbl_filename.grid(row=0, column=1, sticky="w", padx=10)
        
        btn_frame = ttk.Frame(control_panel, style="Panel.TFrame")
        btn_frame.grid(row=0, column=2, padx=10)
        self.btn_select_video = ttk.Button(btn_frame, text="Chọn Video", command=self.select_video, width=12)
        self.btn_select_video.pack(side=tk.LEFT, padx=2)
        self.btn_select_folder = ttk.Button(btn_frame, text="Chọn Folder Ảnh", command=self.select_folder, width=16)
        self.btn_select_folder.pack(side=tk.LEFT, padx=2)

        ttk.Label(control_panel, text="💾 Tên Output:", font=("Segoe UI", 10, "bold")).grid(row=0, column=3, sticky="e", padx=10)
        self.video_name_var = tk.StringVar(value="VIDEO_DA_LAM_MO")
        self.entry_name = ttk.Entry(control_panel, textvariable=self.video_name_var, width=25, font=("Segoe UI", 10))
        self.entry_name.grid(row=0, column=4, sticky="e")

        separator = ttk.Separator(control_panel, orient='horizontal')
        separator.grid(row=1, column=0, columnspan=5, sticky="ew", pady=15)

        # --- Hàng 2: Sliders Cấu hình (Blur & Padding) ---
        
        # 1. Blur Slider
        ttk.Label(control_panel, text="Độ mờ (Sigma/Filter):", font=("Segoe UI", 10, "bold")).grid(row=2, column=0, sticky="w")
        self.blur_scale = ttk.Scale(control_panel, from_=1, to=200, orient=tk.HORIZONTAL, length=200, command=self.update_blur_label)
        self.blur_scale.grid(row=2, column=1, sticky="w", padx=10)
        self.lbl_blur_val = ttk.Label(control_panel, text="25", foreground=self.accent_color, font=("Segoe UI", 11, "bold"))
        self.lbl_blur_val.grid(row=2, column=1, sticky="e", padx=(0, 20)) 
        self.blur_scale.set(25) 

        # 2. Padding Slider
        ttk.Label(control_panel, text="Vùng đệm (Padding):", font=("Segoe UI", 10, "bold")).grid(row=2, column=2, sticky="e", padx=10)
        self.padding_scale = ttk.Scale(control_panel, from_=-0.5, to=1.0, orient=tk.HORIZONTAL, length=200, command=self.update_padding_label)
        self.padding_scale.grid(row=2, column=3, sticky="w", padx=10)
        self.lbl_padding_val = ttk.Label(control_panel, text="0.10", foreground=self.accent_color, font=("Segoe UI", 11, "bold"))
        self.lbl_padding_val.grid(row=2, column=3, sticky="e", padx=(0, 20))
        self.padding_scale.set(0.1)

        # --- Hàng 3: Slider Tốc độ (FPS) ---
        ttk.Label(control_panel, text="Tốc độ (FPS):", font=("Segoe UI", 10, "bold")).grid(row=3, column=0, sticky="w", pady=(15,0))
        self.fps_scale = ttk.Scale(control_panel, from_=1, to=60, orient=tk.HORIZONTAL, length=200, command=self.update_fps_label)
        self.fps_scale.grid(row=3, column=1, sticky="w", padx=10, pady=(15,0))
        self.lbl_fps_val = ttk.Label(control_panel, text="30", foreground="#d35400", font=("Segoe UI", 11, "bold"))
        self.lbl_fps_val.grid(row=3, column=1, sticky="e", padx=(0, 20), pady=(15,0))
        self.fps_scale.set(30)

        # --- Hàng 4: Action Buttons ---
        action_frame = ttk.Frame(control_panel, style="Panel.TFrame")
        action_frame.grid(row=4, column=0, columnspan=5, pady=(20, 0), sticky="ew")
        
        # Button 1: Gaussian Blur
        self.btn_gaussian = ttk.Button(action_frame, text="▶ GAUSSIAN BLUR", command=lambda: self.start_processing('gaussian'), state=tk.DISABLED, width=20)
        self.btn_gaussian.pack(side=tk.LEFT, padx=(0, 10))

        # Button 2: Bilateral Filter (Đã sửa lỗi cú pháp)
        self.style.configure("Bilateral.TButton", background="#28a745", foreground="white", font=("Segoe UI", 10, "bold"))
        self.style.map("Bilateral.TButton", background=[("active", "#218838"), ("disabled", "#cccccc")])
        
        self.btn_bilateral = ttk.Button(action_frame, text="▶ BILATERAL FILTER", command=lambda: self.start_processing('bilateral'), state=tk.DISABLED, width=20, style="Bilateral.TButton")
        self.btn_bilateral.pack(side=tk.LEFT, padx=(0, 20))
        
        self.btn_save = ttk.Button(action_frame, text="▼ LƯU VIDEO", command=self.save_video_as, state=tk.DISABLED, width=15)
        self.btn_save.pack(side=tk.LEFT)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(action_frame, variable=self.progress_var, maximum=100, mode='determinate', length=350)
        self.progress_bar.pack(side=tk.RIGHT, padx=(20, 0))
        
        self.lbl_status = ttk.Label(action_frame, text="Sẵn sàng", style="Status.TLabel")
        self.lbl_status.pack(side=tk.RIGHT)

        # --- 2. VIDEO DISPLAY ---
        video_wrapper_border = tk.Frame(self.master, bg="#d1d1d1", padx=1, pady=1)
        video_wrapper_border.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        video_wrapper = tk.Frame(video_wrapper_border, bg=self.panel_color) 
        video_wrapper.pack(fill=tk.BOTH, expand=True)
        self.video_label = tk.Label(video_wrapper, bg=self.panel_color, text="[KHUNG HÌNH PREVIEW]", fg=self.secondary_text, font=("Segoe UI", 12))
        self.video_label.pack(expand=True, fill=tk.BOTH)

    def update_blur_label(self, val):
        if hasattr(self, 'lbl_blur_val'): self.lbl_blur_val.config(text=f"{int(float(val))}")

    def update_padding_label(self, val):
        if hasattr(self, 'lbl_padding_val'): self.lbl_padding_val.config(text=f"{float(val):.2f}")

    def update_fps_label(self, val):
        if hasattr(self, 'lbl_fps_val'): self.lbl_fps_val.config(text=f"{int(float(val))}")

    def reset_ui_state(self):
        self.btn_gaussian.config(state=tk.NORMAL)
        self.btn_bilateral.config(state=tk.NORMAL)
        self.btn_save.config(state=tk.DISABLED)
        self.stop_video_player.set()
        self.video_label.config(image=None, text="Sẵn sàng xử lý", fg=self.text_color)
        self.current_frame_cache.clear()
        self.progress_var.set(0)

    # --- 1. CHỌN VIDEO ---
    def select_video(self):
        file_path = filedialog.askopenfilename(title="Chọn Video", filetypes=(("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*")))
        if file_path:
            self.current_input_path = file_path
            self.input_mode = 'video'
            cap = cv2.VideoCapture(file_path)
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            cap.release()
            if hasattr(self, 'fps_scale'): self.fps_scale.set(fps if fps > 0 else 30)
            self.video_name_var.set(f"BLURRED_{os.path.basename(file_path).split('.')[0]}")
            self.lbl_filename.config(text=f"Video: {os.path.basename(file_path)}", foreground="#009900")
            self.lbl_status.config(text=f"Đã tải video (FPS gốc: {fps})", foreground=self.text_color)
            self.reset_ui_state()

    # --- 2. CHỌN THƯ MỤC ẢNH ---
    def select_folder(self):
        folder_path = filedialog.askdirectory(title="Chọn Thư mục chứa Ảnh")
        if folder_path:
            self.current_input_path = folder_path
            self.input_mode = 'folder'
            if hasattr(self, 'fps_scale'): self.fps_scale.set(5)
            self.video_name_var.set(f"VIDEO_FROM_IMAGES")
            folder_name = os.path.basename(folder_path)
            self.lbl_filename.config(text=f"Folder: {folder_name}", foreground="#007acc")
            self.lbl_status.config(text="Đã chọn thư mục ảnh (Mặc định: 5 FPS).", foreground=self.text_color)
            self.reset_ui_state()

    # --- XỬ LÝ CHUNG CHO CẢ 2 NÚT ---
    def start_processing(self, mode):
        # mode: 'gaussian' hoặc 'bilateral'
        blur_val = self.blur_scale.get()
        pad_val = self.padding_scale.get()

        if self.current_input_path:
            self.btn_gaussian.config(state=tk.DISABLED)
            self.btn_bilateral.config(state=tk.DISABLED)
            self.btn_select_video.config(state=tk.DISABLED)
            self.btn_select_folder.config(state=tk.DISABLED)
            self.btn_save.config(state=tk.DISABLED)
            
            mode_text = "Gaussian" if mode == 'gaussian' else "Bilateral"
            self.lbl_status.config(text=f"Đang chạy {mode_text}...", foreground="#e67e22")
            self.stop_video_player.set()
            
            # Chọn hàm xử lý
            target_func = process_video_and_create_video_thread if self.input_mode == 'video' else process_images_thread
            
            process_thread = threading.Thread(
                target=target_func, 
                args=(self.current_input_path, blur_val, pad_val, mode, self.update_progress_ui, self.on_processing_complete)
            )
            process_thread.start()
        else:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn Video hoặc Thư mục ảnh trước.")

    def update_progress_ui(self, percent, message):
        self.progress_var.set(percent)
        self.lbl_status.config(text=message, foreground=self.accent_color)

    def on_processing_complete(self, frame_cache):
        self.btn_gaussian.config(state=tk.NORMAL)
        self.btn_bilateral.config(state=tk.NORMAL)
        self.btn_select_video.config(state=tk.NORMAL)
        self.btn_select_folder.config(state=tk.NORMAL)
        
        if frame_cache and len(frame_cache) > 0:
            self.current_frame_cache = frame_cache
            self.lbl_status.config(text="Hoàn thành!", foreground="#009900")
            self.btn_save.config(state=tk.NORMAL)
            current_fps = int(self.fps_scale.get())
            self.play_video(frame_cache, current_fps) 
        else:
            self.lbl_status.config(text="Lỗi hoặc không có dữ liệu.", foreground="red")
            self.btn_save.config(state=tk.DISABLED)

    def play_video(self, frame_cache, fps):
        self.stop_video_player.set()
        if self.video_player_thread and self.video_player_thread.is_alive():
            self.video_player_thread.join()

        self.stop_video_player.clear()
        self.video_player_thread = threading.Thread(target=self._play_video_in_thread, args=(frame_cache, fps)) 
        self.video_player_thread.start()

    def _play_video_in_thread(self, frame_cache, fps):
        if not frame_cache: return
        num_frames = len(frame_cache)
        delay = int(1000 / max(1, fps)) 
        frame_index = 0
        
        while not self.stop_video_player.is_set():
            frame = frame_cache[frame_index]
            cv2_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(cv2_image)
            canvas_width = self.video_label.winfo_width()
            canvas_height = self.video_label.winfo_height()
            if canvas_width > 1 and canvas_height > 1:
                pil_image.thumbnail((canvas_width, canvas_height), Image.LANCZOS)
            img_tk = ImageTk.PhotoImage(pil_image)
            self.master.after(0, lambda i=img_tk: self.video_label.config(image=i, text=""))
            self.video_label.image = img_tk 
            frame_index = (frame_index + 1) % num_frames
            threading.Event().wait(delay / 1000.0) 

    def save_video_as(self):
        if not self.current_frame_cache: return
        default_name = self.video_name_var.get() + ".mp4" 
        output_filename = filedialog.asksaveasfilename(
            defaultextension=".mp4", initialfile=default_name,
            filetypes=(("MP4 files", "*.mp4"), ("All files", "*.*")), title="Lưu Video"
        )
        if output_filename:
            self.lbl_status.config(text="Đang xuất file...", foreground="#e67e22")
            self.master.update()
            save_fps = int(self.fps_scale.get())
            temp_video_path = "temp_video_processing.mp4"
            try:
                frame_cache = self.current_frame_cache
                height, width, _ = frame_cache[0].shape
                out = cv2.VideoWriter(temp_video_path, cv2.VideoWriter_fourcc(*'mp4v'), save_fps, (width, height))
                for frame in frame_cache: out.write(frame)
                out.release()
                
                if self.input_mode == 'video':
                    try:
                        original_clip = VideoFileClip(self.current_input_path)
                        audio = original_clip.audio
                        processed_clip = VideoFileClip(temp_video_path)
                        if audio: final_clip = processed_clip.set_audio(audio)
                        else: final_clip = processed_clip
                        final_clip.write_videofile(output_filename, codec='libx264', audio_codec='aac', logger=None)
                        original_clip.close()
                        processed_clip.close()
                    except Exception as e:
                        print(f"Lỗi ghép Audio: {e}")
                        if os.path.exists(output_filename): os.remove(output_filename)
                        import shutil
                        shutil.copy2(temp_video_path, output_filename)
                else: 
                    processed_clip = VideoFileClip(temp_video_path)
                    processed_clip.write_videofile(output_filename, codec='libx264', audio_codec=None, logger=None)
                    processed_clip.close()

                if os.path.exists(temp_video_path): os.remove(temp_video_path)
                messagebox.showinfo("Thành công", f"Đã lưu video tại:\n{output_filename}")
                self.lbl_status.config(text="Đã lưu xong.", foreground="#009900")
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể lưu file: {e}")
                self.lbl_status.config(text="Lỗi lưu file.", foreground="red")
                if os.path.exists(temp_video_path): os.remove(temp_video_path)

    def on_closing(self):
        self.stop_video_player.set()
        self.master.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceBlurApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()