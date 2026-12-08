import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import cv2
import time
import pandas as pd
from PIL import Image, ImageTk
from ultralytics import YOLO
import os

# ====================== 路径 ======================
MODEL_PATH = "best.pt"
os.environ["Ultralytics_OFFLINE"] = "1"

# ====================== 精准计数YOLO模型（隐藏黄色框） ======================
class AccurateYOLO:
    def __init__(self, model_path=MODEL_PATH):
        self.model = YOLO(model_path)
        self.total_car = 0
        self.tracked_cars = {}
        self.log_data = []
        self.last_time = time.time()
        self.count_area = (100, 300, 1100, 500)

    def detect(self, frame, conf=0.25):
        results = self.model.track(frame, persist=True, conf=conf, iou=0.5)
        current_cars = 0
        annotated = frame.copy()

        if results[0].boxes.id is not None:
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy()
            boxes = results[0].boxes.xyxy.cpu().numpy()

            for idx, cf, cls, box in zip(ids, confs, clss, boxes):
                bx1, by1, bx2, by2 = box
                current_cars += 1
                car_center = ((bx1 + bx2) // 2, (by1 + by2) // 2)

                if idx not in self.tracked_cars:
                    self.tracked_cars[idx] = {
                        "enter_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "leave_time": None,
                        "counted": False,
                        "class": self.model.names[int(cls)],
                        "conf": round(float(cf), 2),
                        "last_seen": time.time()
                    }
                else:
                    self.tracked_cars[idx]["last_seen"] = time.time()

                x1, y1, x2, y2 = self.count_area
                if (x1 < car_center[0] < x2 and y1 < car_center[1] < y2) and not self.tracked_cars[idx]["counted"]:
                    self.tracked_cars[idx]["counted"] = True
                    self.total_car += 1
                    self.log_data.append({
                        "进入时间": self.tracked_cars[idx]["enter_time"],
                        "车辆ID": idx,
                        "车型": self.tracked_cars[idx]["class"],
                        "置信度": self.tracked_cars[idx]["conf"],
                        "计数时间": time.strftime("%Y-%m-%d %H:%M:%S")
                    })

                for car_id in list(self.tracked_cars.keys()):
                    if time.time() - self.tracked_cars[car_id]["last_seen"] > 3:
                        self.tracked_cars[car_id]["leave_time"] = time.strftime("%Y-%m-%d %H:%M:%S")

                cv2.rectangle(annotated, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 255, 0), 2)
                cv2.putText(annotated, f"ID:{idx} {self.model.names[int(cls)]}",
                            (int(bx1), int(by1)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        congestion = "畅通"
        if current_cars >= 6:
            congestion = "拥堵"
        elif current_cars >= 3:
            congestion = "缓慢"

        now = time.time()
        fps = 1 / (now - self.last_time + 1e-6)
        self.last_time = now

        return {
            "frame": annotated,
            "current": current_cars,
            "total": self.total_car,
            "fps": round(fps, 1),
            "congestion": congestion,
        }

    def export_excel(self):
        try:
            if len(self.log_data) == 0:
                messagebox.showwarning("提示", "暂无检测数据！")
                return False
            for data in self.log_data:
                car_id = data["车辆ID"]
                data["离开时间"] = self.tracked_cars.get(car_id, {}).get("leave_time", "未离开")
            df = pd.DataFrame(self.log_data)
            df.to_excel("车流量统计报表_精准版.xlsx", index=False)
            return True
        except Exception as e:
            messagebox.showerror("错误", f"导出失败：{str(e)}")
            return False

# ====================== 现代GUI主界面 ======================
class ModernYOLOGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 智能车流检测系统｜精准计数版")
        self.root.geometry("1280x820")
        self.root.resizable(False, False)
        self.root.configure(bg="#121212")

        self.BG = "#121212"
        self.CARD = "#1E1E1E"
        self.ACCENT = "#0078D4"
        self.TEXT = "#FFFFFF"
        self.SUCCESS = "#10B981"
        self.DANGER = "#EF4444"
        self.WARN = "#F59E0B"

        self.detector = AccurateYOLO()
        self.cap = None
        self.running = False
        self.is_camera = False
        self.video_path = None
        self.conf = 0.25

        self.setup_ui()
        self.update_conf_loop()

    def setup_ui(self):
        top = tk.Frame(self.root, bg="#1A1A1A", height=60)
        top.pack(fill=tk.X)
        tk.Label(top, text="🚗 智能车流检测系统（精准计数版）", font=("微软雅黑",18,"bold"),
                 bg="#1A1A1A", fg=self.TEXT).pack(pady=12, padx=20, anchor="w")

        left = tk.Frame(self.root, bg=self.BG, width=280)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        left.pack_propagate(False)

        def card(parent, text):
            f = tk.Frame(parent, bg=self.CARD)
            tk.Label(f, text=text, font=("微软雅黑",12,"bold"), bg=self.CARD, fg=self.TEXT
                   ).pack(anchor="w", padx=12, pady=8)
            return f

        info = card(left, "模型信息")
        info.pack(fill=tk.X, pady=4)
        tk.Label(info, text="• 模型：YOLOv8", bg=self.CARD, fg="#AAAAAA", font=("Consolas",10)
                ).pack(anchor="w", padx=12, pady=2)
        self.conf_lab = tk.Label(info, text=f"• 置信度：0.25", bg=self.CARD, fg="#AAAAAA", font=("Consolas",10))
        self.conf_lab.pack(anchor="w", padx=12, pady=2)

        slide = card(left, "参数调节")
        slide.pack(fill=tk.X, pady=4)
        self.slider = ttk.Scale(slide, from_=0.1, to=0.9, value=0.25)
        self.slider.pack(fill=tk.X, padx=12, pady=10)

        btn_area = card(left, "检测控制")
        btn_area.pack(fill=tk.BOTH, expand=True, pady=4)
        btn_style = {"font":("微软雅黑",11),"bd":0,"fg":"white","relief":"flat"}

        def mbtn(parent, text, color, cmd):
            b = tk.Button(parent, text=text, bg=color, activebackground=color,**btn_style,command=cmd)
            b.pack(fill=tk.X, padx=12, pady=5)
            return b

        mbtn(btn_area, "选择视频", self.ACCENT, self.open_file)
        mbtn(btn_area, "外接道路摄像头", self.SUCCESS, self.open_road_cam)  # 改名+改功能
        mbtn(btn_area, "开始检测", self.WARN, self.start)
        mbtn(btn_area, "停止检测", self.DANGER, self.stop)
        mbtn(btn_area, "导出Excel", self.ACCENT, self.export_report)
        mbtn(btn_area, "重置计数", "#888888", self.reset_count)

        logc = card(left, "系统日志")
        logc.pack(fill=tk.BOTH, expand=True, pady=4)
        self.log = scrolledtext.ScrolledText(logc, bg="#242424", fg="#CCC", font=("Consolas",9), bd=0)
        self.log.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)

        right = tk.Frame(self.root, bg=self.BG)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.canvas = tk.Label(right, bg="#1A1A1A", bd=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        dash = tk.Frame(right, bg=self.CARD, height=70)
        dash.pack(fill=tk.X, pady=8)
        dash.pack_propagate(False)

        self.lab_cur = tk.Label(dash, text="当前：0", font=("微软雅黑",14), bg=self.CARD, fg=self.SUCCESS)
        self.lab_cur.pack(side=tk.LEFT, padx=20, pady=20)

        self.lab_total = tk.Label(dash, text="累计：0", font=("微软雅黑",14), bg=self.CARD, fg=self.WARN)
        self.lab_total.pack(side=tk.LEFT, padx=20)

        self.lab_cong = tk.Label(dash, text="状态：待机", font=("微软雅黑",14), bg=self.CARD, fg=self.ACCENT)
        self.lab_cong.pack(side=tk.LEFT, padx=20)

        self.lab_fps = tk.Label(dash, text="FPS：0", font=("微软雅黑",14), bg=self.CARD, fg="#AAAAAA")
        self.lab_fps.pack(side=tk.RIGHT, padx=20)

    def log_print(self, msg):
        t = time.strftime("%H:%M:%S")
        self.log.insert(tk.END, f"[{t}] {msg}\n")
        self.log.see(tk.END)

    def update_conf_loop(self):
        self.conf = round(self.slider.get(),2)
        self.conf_lab.config(text=f"• 置信度：{self.conf:.2f}")
        self.root.after(100, self.update_conf_loop)

    def open_file(self):
        path = filedialog.askopenfilename(filetypes=[("视频","*.mp4;*.avi;*.mov")])
        if path:
            self.video_path = path
            self.is_camera = False
            self.log_print(f"已选择视频：{os.path.basename(path)}")

    # ====================== 关键修改：只打开外接摄像头，不打开前置 ======================
    def open_road_cam(self):
        cap = cv2.VideoCapture(1)  # 1 = 外接USB摄像头，0 = 电脑前置
        if cap.isOpened():
            cap.release()
            self.video_path = 1
            self.is_camera = True
            self.log_print("已连接【外接道路摄像头】")
        else:
            messagebox.showwarning("提示", "未检测到外接摄像头！\n请插入USB摄像头后重试")
            self.log_print("未检测到外接摄像头")

    def export_report(self):
        if self.detector.export_excel():
            messagebox.showinfo("成功", "精准版Excel报表已导出！\n文件名：车流量统计报表_精准版.xlsx")

    def reset_count(self):
        self.detector.total_car = 0
        self.detector.tracked_cars = {}
        self.lab_total.config(text="累计：0")
        self.log_print("已重置计数")

    def start(self):
        if self.running: return
        if not self.video_path:
            messagebox.showwarning("提示","请先选择视频或连接摄像头")
            return
        self.cap = cv2.VideoCapture(self.video_path)
        self.running = True
        self.log_print("开始检测")
        self.update_frame()

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.log_print("已停止检测")

    def update_frame(self):
        if not self.running: return
        ret, frame = self.cap.read()
        if not ret:
            self.stop()
            self.log_print("播放完成")
            return

        res = self.detector.detect(frame, self.conf)
        anno = res["frame"]

        img = cv2.cvtColor(anno, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        img = img.resize((1000, 650))
        imgtk = ImageTk.PhotoImage(img)
        self.canvas.imgtk = imgtk
        self.canvas.config(image=imgtk)

        self.lab_cur.config(text=f"当前：{res['current']}")
        self.lab_total.config(text=f"累计：{res['total']}")
        self.lab_cong.config(text=f"状态：{res['congestion']}")
        self.lab_fps.config(text=f"FPS：{res['fps']}")

        self.root.after(10, self.update_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = ModernYOLOGUI(root)
    root.mainloop()