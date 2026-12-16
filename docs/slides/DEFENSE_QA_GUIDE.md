# Hướng dẫn Thuyết trình 12 Phút & Phản biện Q&A — Deep Frame Generation (`dfg`)

- **Học phần**: Nhập môn Học máy và Khai phá dữ liệu (`IT3190`, Mã lớp: `175684`) — Đại học Bách khoa Hà Nội (SoICT)
- **Giảng viên hướng dẫn**: Thân Quang Khoát
- **Nhóm thực hiện**: Trần Tuấn Anh (`202416124`) · Lê Thành Trung (`202400076`) · Nguyễn Tuấn Long (`202416269`)
- **Ngày bảo vệ**: 16/12/2026 | **Hạn nộp Teams**: 23/12/2026
- **Tổng thời lượng mục tiêu**: **11 phút 00 giây** (dư đúng 1 phút đệm an toàn dưới trần 12 phút; kịch bản liền mạch cho **1 người trình bày xuyên suốt**, dễ dàng linh hoạt nếu cần chia đoạn).

---

## 1. Checklist Chuẩn bị Trước Giờ Bảo vệ (2 phút trước khi lên bảng)

Chỉ cần mở **duy nhất 1 tệp PowerPoint**: `docs/slides/dfg_defense_slides.pptx` (**30 slide mạch chính** siêu trực quan trên frame Rubik/xe đạp thật + **6 slide Phụ lục Q&A `A1`–`A6`** nằm ngay sau trang Cảm ơn & Q&A để trả lời mọi câu hỏi lý thuyết sâu của Thầy Thân Quang Khoát mà không làm đứt mạch kể chuyện 11 phút; **0 chuyển cảnh slide, 0 fade**, dùng **Appear tức thì** trên mạch chính và **hiện sẵn 100%** trên Phụ lục `A1`–`A6`; nhúng sẵn **5 video MP4 H.264**, không cần live demo):

1. Mở bằng **Microsoft PowerPoint** (hoặc LibreOffice Impress) ở chế độ **Presenter View** để vừa chiếu toàn màn hình cho Hội đồng, vừa xem sẵn **Speaker Notes** và bảng mã nhảy nhanh Phụ lục Q&A (`31`–`36`) ở ngay Slide 30.
2. Bấm chạy thử nhanh các video nhúng tại **Slide 23** (Truck + HSV Flow), **Slide 24** (Cyclist Style Ablation), **Slide 26** (Rubik 120 FPS GT vs IFNet), và **Slide 27** (Video gốc 30 FPS 1.5s vs Kết quả IFNet 4× Slow-Motion 5.9s).
3. Nếu cần dựng lại 9 hình minh họa phương pháp (`docs/report/images/method_01..09.png`) và tệp `.pptx`, chạy:
   ```bash
   uv run python scripts/generate_method_figures.py
   uv run --with python-pptx python scripts/build_defense_slides.py
   ```

---

## 2. Kịch bản Mạch chính 30 Slide (11:00 liền mạch) & 6 Slide Phụ lục Q&A (`A1`–`A6`)

| Chặng | Nội dung | Slide | Thời lượng | Mốc đồng hồ |
| :--- | :--- | :---: | :---: | :---: |
| **Mở đầu & Phần 1** | Bìa, Mục lục, Ghosting vs VFI trên Rubik thật & 4 thách thức | 1 → 5 | **1:50** | `0:00 – 1:50` |
| **Phần 2** | Cơ sở lý thuyết (Flow/Warp/Occlusion, Coarse-to-Fine 4 mức, $K=4$) | 6 → 9 | **1:45** | `1:50 – 3:35` |
| **Phần 3** | Ma trận công bằng + 4 slide riêng cho FLAVR, EMA-VFI, IFNet, FILM | 10 → 15 | **2:20** | `3:35 – 5:55` |
| **Phần 4** | Dữ liệu Adobe240, Trực giác VGG Gram Style Loss & Pipeline 3 cơ chế | 16 → 19 | **1:45** | `5:55 – 7:40` |
| **Phần 5** | Benchmark 20 clip, Pareto 720p, 2 Ablation & 5 Video nhúng (S23, S24, S26, S27) | 20 → 27 | **2:45** | `7:40 – 10:25` |
| **Phần 6** | Kết luận, Hạn chế trung thực, Hướng phát triển & **Cảm ơn / Q&A** | 28 → 30 | **0:35** | `10:25 – 11:00` |

### Bản đồ nhảy nhanh Phụ lục Q&A (nằm sau Slide 30 — gõ số slide + `Enter` trong PowerPoint)

| Phím nhảy | Nhãn | Nội dung Công thức / Chứng minh (Hiện sẵn 100%, không cần click) |
| :---: | :---: | :--- |
| **`31` + Enter** | **A1** | Vì sao tối ưu $L_2$/$L_1$ dẫn tới ảnh mờ (Ill-posed multimodal posterior & Bayes Risk $\mathbb{E}$ / $\mathrm{median}$) |
| **`32` + Enter** | **A2** | Backward Warping khả vi (vs Forward holes), $\mathrm{logit}(1-t)$, sai số Taylor bậc 2 ($\|a\|/8$) & ngoại suy $K=4$ không chia $t$ |
| **`33` + Enter** | **A3** | Độ phức tạp Toán học: FLAVR 5D (`2,979 GMACs`, `5.89 GB`) vs EMA-VFI Window Attention vs IFNet 2D Cached |
| **`34` + Enter** | **A4** | Công thức 4 Hàm Loss (`float32`): Charbonnier, Laplacian 4 mức, LPIPS, VGG Gram & cân chỉnh thực đo $\lambda = 40$ |
| **`35` + Enter** | **A5** | Định lý Perception–Distortion (Blau & Michaeli, CVPR 2018) + Đồ thị thực chứng `Base → Style FT → FILM` |
| **`36` + Enter** | **A6** | Toán học Pipeline (Raised-Cosine $C^1$, Wasserstein 1D/EMD, Shadow Gate) & 4 Độ đo / Chống leakage / Domain Shift |

---

### Mở đầu & Phần 1 — Bài toán & Thách thức (`0:00 – 2:05`)

- **Slide 1 — Trang bìa (`0:00 – 0:25`)**:
  > "Em xin chào Thầy Thân Quang Khoát và Hội đồng. Hôm nay em xin đại diện nhóm gồm Trần Tuấn Anh, Lê Thành Trung và Nguyễn Tuấn Long trình bày đề tài **Deep Frame Generation**: nghiên cứu, tự huấn luyện từ đầu và so sánh công bằng ba trường phái kiến trúc học sâu cho bài toán nội suy khung hình video 4× (30 → 120 FPS), đối chiếu với pretrained **Google FILM** và kiểm chứng định lượng trên video 120 FPS tự quay thực tế."
- **Slide 2 — Mục lục tổng quan (`0:25 – 0:45`)**:
  > "Bài trình bày đi qua 6 phần theo mạch câu chuyện: từ bài toán thực tế và cơ sở lý thuyết, đến 3 kiến trúc ngang tầm tham số, quy trình huấn luyện và pipeline thực tế, trọng tâm là các kết quả benchmark cùng 3 ablation study, Live Demo và kết luận."
- **Slide 3 — Chuyển Phần 1 (`0:45 – 0:50`)**: *"Đầu tiên, vì sao bài toán này lại khó?"*
- **Slide 4 — Vì sao không thể chỉ lấy trung bình khung hình? (`0:50 – 1:25`)**:
  > "Điện thoại phổ thông quay 30 FPS, còn quay 240 FPS gốc rất kén sáng và nặng bộ nhớ. Nếu chỉ lấy trung bình $(I_0 + I_1)/2$, phép cộng không hề mô hình hóa chuyển động mà chỉ tạo hai bóng ma (**ghosting**) chồng lên nhau. **Video Frame Interpolation (VFI)** dùng mạng học sâu ước lượng quỹ đạo để sinh ra khung hình trung gian sắc nét."
- **Slide 5 — Mục tiêu 4× Slow-Motion & 4 Thách thức (`1:25 – 2:05`)**:
  > "Mọi mô hình đều tuân thủ chung một contract: nhận $K$ khung hình neo ($K=2$ hoặc $K=4$) và sinh đúng 3 khung tại $t = 0.25, 0.50, 0.75$, nâng số khung từ $N$ lên $4N - 3$. Bốn thách thức xuyên suốt đề tài là: chuyển động nhanh 40–80 px có gia tốc và rẽ cong; vùng che khuất (**occlusion / disocclusion**); nghịch lý PSNR cao nhưng ảnh vẫn mờ do hàm loss $L_1$/Charbonnier; và giới hạn **12 GB VRAM** trên laptop kèm lỗi cắt cảnh, rung nền tĩnh ở video thật."

### Phần 2 — Cơ sở lý thuyết (`1:50 – 3:35`)

- **Slide 6 — Chuyển Phần 2 (`1:50 – 1:55`)**: *"Các kiến trúc VFI hiện đại giải quyết bài toán này bằng ba trụ cột."*
- **Slide 7 — Optical Flow, Backward Warping & Occlusion Mask (`1:55 – 2:30`)**:
  > "Thay vì vẽ lại toàn bộ ảnh từ đầu, mạng dự đoán **Optical Flow** để kéo trực tiếp pixel sắc nét từ $I_0$ và $I_1$. Ta dùng **Backward Warping** chứ không dùng Forward Splatting vì kéo ngược điền kín 100% ảnh đích không để lại lỗ trống và khả vi mượt qua bilinear interpolation. Sau đó **Occlusion Mask** $M_t \in [0, 1]$ tự học chọn pixel từ khung nào ở những vùng bị che khuất."
- **Slide 8 — Coarse-to-Fine Optical Flow Pyramid (`2:30 – 3:05`)**:
  > "Bộ lọc $3 \times 3$ ở ảnh gốc không nhìn xa tới 64 pixel, nhưng khi thu nhỏ về tỷ lệ $1/8$ thì 64 pixel chỉ còn 8 pixel — mạng bắt hướng tổng thể ở tầng $1/8$, phóng đôi ×2 qua từng tầng $1/4 \to 1/2 \to 1/1$ và chỉ cộng thêm phần residual $\Delta F$ để sắc nét dần."
- **Slide 9 — Context Window: Vì sao mở rộng từ $K = 2$ lên $K = 4$? (`3:05 – 3:35`)**:
  > "Nếu chỉ nhìn $K=2$ ($I_0, I_1$), mô hình buộc phải giả định chuyển động thẳng đều; bổ sung khung quá khứ $I_{-1}$ và tương lai $I_2$ giúp mô hình nắm bắt được gia tốc và quỹ đạo cong của vật thể chuyển động nhanh."

### Phần 3 — Ba kiến trúc ngang tầm tham số (`3:35 – 5:55`)

- **Slide 10 — Chuyển Phần 3 (`3:35 – 3:40`)**: *"Nhóm đưa ba trường phái kiến trúc vào một cuộc đua công bằng."*
- **Slide 11 — Cuộc đua công bằng (~10–11.35M) & Mốc Google FILM (`3:40 – 4:10`)**:
  > "Cả ba mô hình tự huấn luyện từ đầu đều được cân chỉnh gọn trong dải **9.99–11.35 triệu tham số**, chung padding bội số 64, chung dữ liệu Adobe240 và ngân sách GPU 12 GB: **FLAVR** (3D CNN không dùng flow), **EMA-VFI** (lai Shifted-Window Transformer), và **IFNet** (Optical Flow 4 tỷ lệ). Đặt cạnh đó là **Google FILM** (34.44M tham số — lớn gấp 3 lần, pretrained trên 51K cảnh Vimeo-90K) làm mốc đối chiếu khách quan."
- **Slide 12 — Kiến trúc 1 · FLAVR (9.99M): Flow-Free (2+1)D 3D U-Net (`4:10 – 4:35`)**:
  > "**[20s trực giác]** FLAVR coi 4 khung hình như một khối lập phương 3D (không gian × thời gian), hoàn toàn không đo Optical Flow. Mạng tách 3D Conv thành $(2+1)$D (không gian $1\times 3\times 3$ rồi thời gian $3\times 1\times 1$) qua bottleneck $H/8$ (2 khối, 360 kênh) mà giữ nguyên trục $K=4$. Ưu điểm là 1 lượt forward cộng residual vào cross-fade ra luôn cả 3 khung; nhược điểm là giữ khối 5D ở $H, H/2$ ngốn **2,979 GMACs & 5.89 GB VRAM** và dễ tạo bóng ma khi chuyển động vượt receptive field."
- **Slide 13 — Kiến trúc 2 · EMA-VFI (10.96M): Hybrid Shifted-Window Transformer (`4:35 – 5:00`)**:
  > "**[20s trực giác]** Thay vì chỉ trượt bộ lọc $3\times 3$, EMA-VFI dùng Transformer Attention để tự so khớp vật thể giữa $I_0$ và $I_1$. Để tránh Attention toàn ảnh $O((HW)^2)$ tràn 12 GB VRAM, mạng nén về $H/4, H/8$ rồi chia lưới ô $8\times 8$, sang khối lẻ dịch lưới $+4$ px nối thông vách ô kèm AdaLN báo mốc $t$. Kết quả giữ cạnh tốt hơn FLAVR nhưng 6 khối Attention đẩy độ trễ 720p lên **640 ms (6.2 FPS)**."
- **Slide 14 — Kiến trúc 3 · IFNet (11.35M): Multiscale Optical Flow + Refinement U-Net (`5:00 – 5:35`)**:
  > "**[20s trực giác]** IFNet là ngôi sao dẫn đầu biên Pareto nhờ chia việc rõ ràng thành 3 bước: (1) Nhánh trên chỉ nhận ảnh RGB đo hướng chuyển động từ thô đến mịn ($1/8 \to 1/1$) ở `float32`, tách khỏi Context Encoder nên trường flow sạch nhiễu; (2) Nhánh dưới trích đặc trưng 4 mức 1 lần dùng chung cả 3 mốc $t$ và ngoại suy $K=4$ an toàn $F(t\to -1) = 2F(t\to 0) - F(t\to 1)$ không chia cho $t$; (3) Refinement U-Net vá phần dư $|\Delta\text{RGB}|$ ở vùng che khuất, đạt **30.04 dB · 13.0 FPS · 2.69 GB VRAM**."
- **Slide 15 — Mốc đối chiếu ngoài · Google FILM (34.44M, Pretrained) (`5:35 – 5:55`)**:
  > "Mốc đối chiếu ngoài là **Google FILM** (34.44M, pretrained trên 51,312 cảnh Vimeo-90K với VGG Style Loss), dùng trọng số TorchScript chính thức không huấn luyện lại và nội suy 4× bằng đệ quy chia đôi $t = 0.5$."

### Phần 4 — Huấn luyện & Pipeline thực tế (`5:55 – 7:40`)

- **Slide 16 — Chuyển Phần 4 (`5:55 – 6:00`)**: *"Tiếp theo là quy trình huấn luyện, trực giác hàm loss và pipeline video thực tế."*
- **Slide 17 — Dữ liệu Adobe240, Multi-Stride Training & Hội tụ (`6:00 – 6:35`)**:
  > "133 clip Adobe240 được tách độc lập theo thư mục clip (93 train / 20 val / 20 test) để tuyệt đối chống **data leakage**. Đợt đầu nhóm giải nén nhầm nhánh 30 FPS khiến cả 3 mạng kẹt ở 23 dB; sửa sang luồng 240 FPS gốc lập tức bật lên 36 dB. Nhóm dùng **Multi-Stride Training** (stride 4, 8, 12, 16), crop $384 \times 384$, mixed precision `bfloat16`, effective batch = 8, composite loss ở `float32` (Charbonnier + Laplacian 5 tầng đều + VGG LPIPS). Cả 4 mô hình hội tụ êm sau 15 epoch, dẫn đầu là IFNet $K=4$ đạt Val **36.42 dB** sau 4 giờ trên RTX 4080."
- **Slide 18 — Trực giác VGG-16 Gram Style Loss & Perception–Distortion (`6:35 – 7:05`)**:
  > "Trên ảnh người đi xe đạp chạy nhanh, IFNet Base đúng vị trí nhưng tay lái hơi mềm do $L_1$/Charbonnier trung bình hóa các khả năng. Giữ nguyên 93 clip Adobe240, chỉ fine-tune thêm 3 epoch với VGG-16 Gram Style Loss ($\lambda=40$), sai lệch Ma trận Gram trên tầng `relu2_2` giảm hơn 3.3× (từ 23.4 xuống $7.0 \times 10^{-4}$), kéo độ sắc nét về sát Ground Truth."
- **Slide 19 — Pipeline Inference cho Video Thực tế & Khai báo Thư viện (`7:05 – 7:40`)**:
  > "Để chạy ổn định video 1080p/4K dài nhiều phút trong 12 GB VRAM, nhóm xây dựng 3 cơ chế: (1) Streaming FFmpeg RAM hằng số + **Raised-Cosine Spatial Tiling** 768 px không lộ đường nối; (2) **Scene-Cut Guard** ($0.5\text{ MAD} + 0.5\text{ EMD}$ vọt lên `0.274`) chặn bóng ma tại vết cắt cảnh; (3) **Shadow-Aware Anti-Bleed Gate** khóa nền bàn phím tĩnh chịu được bóng đổ (`+0.57 dB`). **Khai báo minh bạch ở chân slide**: nhóm tự cài đặt 3 mô hình, hàm loss và pipeline trên PyTorch; sử dụng các thư viện chuẩn `torchvision` (VGG-16), `lpips`, `FFmpeg`, `OpenCV`, `Gradio` và checkpoint pretrained Google FILM làm mốc đối chiếu ngoài."

### Phần 5 — Thực nghiệm, Ablation Study & Video Demo (`7:40 – 10:25`)

- **Slide 20 — Chuyển Phần 5 (`7:40 – 7:45`)**: *"Bây giờ là kết quả thực nghiệm trên 20 clip chưa từng thấy và 3 kiểm chứng quan trọng."*
- **Slide 21 — Kết quả chính trên 20 Unseen Clips (`7:45 – 8:15`)**:
  > "Giao thức đánh giá lấy đều 10 cửa sổ trên từng clip trong đủ 20 clip test (600 khung/stride). **IFNet ($K=4$)** dẫn đầu PSNR ở cả 3 mức chuyển động: đạt **30.04 dB** ở Stride 8, hơn FLAVR và EMA-VFI trên **2.2 dB** và vượt cả Google FILM 34.4M (**+0.85 dB**). Ở chiều ngược lại, FLAVR tăng LPIPS vọt lên 0.2340 ở Stride 12 vì không warp pixel, còn FILM vẫn giữ LPIPS tốt nhất (`0.1142`)."
- **Slide 22 — Biên Pareto 720p HD (`8:15 – 8:40`)**:
  > "Đo phần cứng 720p trên RTX 4080 lộ ra nghịch lý thú vị: **FLAVR** nhẹ tham số nhất (9.99M) nhưng tensor 5D đẩy lên gần **2,979 GMACs** và **5.89 GB VRAM**! Ngược lại, họ **IFNet** thống trị biên Pareto: bản $K=4$ đạt **13.0 FPS** (nhanh **2.4× FILM** và **1.7× FLAVR**) chỉ tốn **2.69 GB VRAM**, còn bản $K=2$ đạt **16.4 FPS**."
- **Slide 23 — Video nhúng 1: Xe bán tải 720p & HSV Optical Flow (`8:40 – 9:00`)**:
  > *(Bấm phát video ngay trên slide ~6 giây)* "Đây là video trực tiếp IFNet 4× đặt cạnh bản đồ HSV Optical Flow. Trường flow bám chặt thân xe bán tải, giữ sắc nét lưới tản nhiệt và đèn pha — đạt **22.88 dB** trên vùng phóng đại so với FILM **16.35 dB**."
- **Slide 24 — Ablation 1 & Video nhúng 2: VGG-16 Gram Style Loss (`9:00 – 9:25`)**:
  > *(Bấm phát video 3 khung cạnh nhau ~6 giây)* "Ở cảnh xe đạp chạy nhanh, IFNet Base đúng vị trí nhưng tay lái hơi mềm so với FILM. Giữ nguyên 93 clip Adobe240 và chỉ fine-tune thêm **3 epoch (44 phút)** với **VGG-16 Gram Style Loss ($\lambda = 40$)**, độ nét tay lái và nếp áo bật lên gần sát FILM, LPIPS cải thiện ở cả Stride 8 và 12, đổi lại PSNR giảm 0.52 dB (còn 29.52 dB, vẫn hơn FILM 29.19 dB) — minh chứng rõ ràng cho **Perception–Distortion Tradeoff**."
- **Slide 25 — Ablation 2: Context Window $K = 2$ vs $K = 4$ (`9:25 – 9:45`)**:
  > "Đối chứng IFNet $K=2$ cho thấy chỉ tăng **+3.6% tham số** lên $K=4$ đã kéo PSNR tăng **+1.41 dB** ở Stride 8, và tăng **+2.6 đến +3.0 dB** trên các clip hành động khó nhất bên trái biểu đồ — chính $K=4$ là bước ngoặt đưa IFNet (30.04 dB) vượt mốc FILM (29.19 dB)."
- **Slide 26 — Out-of-Domain 120 FPS & Video nhúng 3: Giải Rubik tự quay (`9:45 – 10:05`)**:
  > *(Bấm phát video 120 FPS GT vs IFNet ~6 giây)* "Để kiểm chứng công tâm ngoài miền Adobe240, nhóm tự quay clip giải Rubik 120 FPS gốc bằng iPhone, chủ động bỏ 75% khung xuống 30 FPS rồi nội suy ngược và chấm thẳng 405 khung Ground Truth thật. Bật **Anti-Bleed Gate** tăng thẳng **+0.57 dB** lên **33.09 dB** và đạt **SSIM 0.9083 cao nhất toàn bộ 7 cấu hình** (vượt cả FILM). Đồng thời nhóm ghi nhận trung thực FILM nhỉnh hơn +0.54 dB PSNR ngoài miền nhờ 51K cảnh Vimeo-90K."
- **Slide 27 — Demo Video: Đầu vào 30 FPS vs Kết quả 4× Slow-Motion (`10:05 – 10:25`)**:
  > *(Bấm phát video bên trái 1.5 giây, sau đó bấm phát video bên phải 5.9 giây ngay trên slide)* "Để khép lại phần trực quan, bên trái là đoạn video đầu vào gốc 720p 30 FPS chỉ dài 1.5 giây với 45 khung hình. Bên phải là đầu ra 4× Slow-Motion do chính **IFNet ($K=4$)** nội suy sinh thêm 132 khung trung gian thành đúng **177 khung hình** ($4N - 3$, dài 5.9 giây), giữ chuyển động mượt mà và sắc nét từng chi tiết lưới tản nhiệt, đèn pha."

### Phần 6 — Kết luận & Q&A (`10:25 – 11:00`)

- **Slide 28 — Chuyển Phần 6 (`10:25 – 10:30`)**: *"Sau cùng là kết luận, hạn chế trung thực và hướng phát triển."*
- **Slide 29 — Kết luận, Hạn chế trung thực & Hướng phát triển (`10:30 – 10:55`)**:
  > "Khép lại bài trình bày, nhóm đúc kết 3 đóng góp cốt lõi: IFNet ($K=4$) dẫn đầu biên Pareto (30.04 dB, 13.0 FPS, 2.69 GB VRAM), 3 thí nghiệm ablation định lượng rõ ràng, và pipeline xử lý video thực tế hoàn chỉnh. Nhóm thẳng thắn nhìn nhận 2 hạn chế về quy mô 93 clip Adobe240 và ca biên Stride 12 / ngưỡng Scene-Cut cố định, từ đó đề xuất hướng phát triển pretrain Vimeo-90K + Style Loss, mở rộng flow pyramid 5 mức cùng TensorRT FP16 đạt >30 FPS real-time."
- **Slide 30 — Cảm ơn & Q&A (`10:55 – 11:00`)**:
  > "Em xin cảm ơn Thầy Thân Quang Khoát và Hội đồng đã lắng nghe! Nhóm rất mong nhận được câu hỏi và góp ý của Thầy ạ."

---

## 3. Top 12 Câu hỏi Phản biện Khó Nhất & Câu Trả lời Sắc bén (20–30 giây/câu)

> **Nguyên tắc vàng khi trả lời Thầy Thân Quang Khoát**: Đi thẳng vào bản chất toán học/ML trong 2 câu đầu → trích ngay 1 con số thực nghiệm đã kiểm chứng của nhóm → thừa nhận trung thực giới hạn nếu có. Không vòng vo!

### Câu 1: Vì sao trong VFI người ta dùng Backward Warping chứ không dùng Forward Warping (Splatting)?
- **Ý Thầy kiểm tra**: Hiểu bản chất phép biến đổi tọa độ ảnh và tính khả vi trong học sâu.
- **Trả lời (~25s)**:
  > "Thưa Thầy, nếu dùng Forward Warping đẩy từng pixel từ $I_0$ sang đích theo flow thuận $F_{0 \to t}$, hai vấn đề lập tức xảy ra: một là nhiều pixel nguồn có thể đập chồng vào cùng một ô đích (phải xử lý xung đột Z-buffering), hai là những ô đích không có mũi tên nào trỏ tới sẽ thành **lỗ trống (holes)** khi vật thể tách nhau ra. Ngược lại, **Backward Warping** đi qua từng tọa độ $(x,y)$ trên ảnh đích, hỏi ngược $F_{t \to 0}(x,y)$ rồi lấy mẫu song tuyến tính (bilinear sampling) trên lưới chuẩn hóa $[-1, 1]^2$. Nhờ đó ảnh đích luôn được điền kín 100% không có lỗ trống, đồng thời phép lấy mẫu song tuyến tính khả vi theo cả tọa độ flow nên lan truyền ngược rất mượt."

### Câu 2: Tại sao hàm mất mát Charbonnier ($L_1$ làm trơn) cho PSNR cao nhưng nhìn mắt lại mờ ở vật thể chạy nhanh?
- **Ý Thầy kiểm tra**: Bản chất thống kê của Risk Minimization (Bayes optimal predictor của $L_2$/$L_1$).
- **Trả lời (~25s)**:
  > "Thưa Thầy, về mặt thống kê, khi một vật thể di chuyển rất nhanh như tay lái xe đạp, phân phối hậu nghiệm $p(I_t \mid I_0, I_1)$ trở nên đa đỉnh (multimodal) vì có độ bất định vị trí vài pixel. Theo lý thuyết cực tiểu hóa rủi ro, nghiệm tối ưu của $L_2$ là kỳ vọng có điều kiện $\mathbb{E}[I_t \mid I_0, I_1]$ và của $L_1$/Charbonnier là trung vị theo từng pixel — cả hai đều ép mô hình **trung bình hóa các khả năng** để giảm sai số kỳ vọng, tạo ra ảnh mềm/mờ dù điểm PSNR đẹp. Thực nghiệm Ablation 1 của nhóm chứng minh trực tiếp điều này: giữ nguyên 93 clip Adobe240, chỉ tinh chỉnh thêm 3 epoch với VGG Gram Style Loss thì độ nét bật lên gần sát FILM, LPIPS cải thiện, đổi lại PSNR giảm 0.52 dB (từ 30.04 xuống 29.52 dB)."

### Câu 3: Ma trận Gram trong VGG-16 Style Loss đo cái gì về mặt toán học? Tại sao nhóm chọn trọng số $\lambda_{\text{style}} = 40.0$?
- **Ý Thầy kiểm tra**: Không "copy tham số mù quáng", hiểu bản chất Gram matrix & scale calibration.
- **Trả lời (~30s)**:
  > "Thưa Thầy, với bản đồ đặc trưng $F_\ell \in \mathbb{R}^{C_\ell \times H_\ell W_\ell}$ ở tầng $\ell$ của VGG-16, ma trận Gram $\mathcal{G}_\ell = \frac{1}{C_\ell H_\ell W_\ell} F_\ell F_\ell^\top \in \mathbb{R}^{C_\ell \times C_\ell}$ đo **tương quan thống kê không gian bất biến vị trí** giữa mọi cặp kênh đặc trưng (tức kết cấu và phân bố tần số cao của ảnh). Ảnh bị làm mờ do $L_1$ bị suy giảm mạnh năng lượng ở các kênh cạnh/kết cấu nên lệch rất xa ma trận Gram của ảnh thật; phạt $L_1$ giữa hai ma trận Gram ép mạng tái tạo lại đúng thống kê độ sắc nét.
  > Còn con số $\lambda_{\text{style}} = 40.0$ không phải đoán mò: nhóm đo trực tiếp độ lớn thô trên tập validation thấy $\mathcal{L}_{\text{Style}} \approx 4.4 \times 10^{-4}$, nhỏ hơn $\mathcal{L}_{\text{Charb}} \approx 1.8 \times 10^{-2}$ đúng khoảng 40 lần, nên nhân 40 giúp gradient của hai thành phần cân bằng nhau ngay từ bước đầu."

### Câu 4: Định lý Perception–Distortion Tradeoff thể hiện thế nào trong kết quả của nhóm? Vậy triển khai thực tế nên chọn bản Base hay bản Style FT?
- **Ý Thầy kiểm tra**: Khả năng diễn giải đánh đổi lý thuyết thành quyết định kỹ thuật.
- **Trả lời (~25s)**:
  > "Thưa Thầy, Blau và Michaeli (CVPR 2018) chứng minh không tồn tại một bộ ước lượng nào đồng thời đạt cực tiểu sai số điểm ảnh (Distortion — PSNR) và cực tiểu khoảng cách phân phối thị giác (Perception — LPIPS). Trên bộ kiểm thử Adobe240 của nhóm, **IFNet Base** đạt đỉnh PSNR (**30.04 dB** ở Stride 8, LPIPS `0.1163`), còn **IFNet + Style FT** đẩy LPIPS tốt hơn (`0.1158` ở Stride 8, `0.1575` ở Stride 12) và nét hơn hẳn bằng mắt, nhưng PSNR giảm xuống `29.52 dB`. Trong thực tế, nếu ứng dụng cần đo đạc khoa học/y tế cần bảo toàn cường độ điểm ảnh chuẩn thì chọn Base; còn ứng dụng quay chậm giải trí cho mắt người xem thì chọn Style FT."

### Câu 5: Vì sao FLAVR có số tham số ít nhất (9.99M) nhưng lại tốn nhiều GMACs (2,979) và VRAM (5.89 GB) nhất ở 720p?
- **Ý Thầy kiểm tra**: Phân biệt Parameter count vs Activation memory & FLOPs trong mạng 3D CNN.
- **Trả lời (~25s)**:
  > "Thưa Thầy, số tham số chỉ phản ánh kích thước trọng số của bộ lọc, còn GMACs và VRAM phụ thuộc mạnh vào **kích thước tensor kích hoạt (activations)** đi qua bộ lọc đó. Trong FLAVR, 4 khung hình đầu vào được giữ nguyên thành tensor 5 chiều $(B, C, K=4, H, W)$ xuyên suốt các tầng độ phân giải cao $H \times W$ và $H/2 \times W/2$ với 60 đến 120 kênh, nên mỗi lớp tích chập 3D $(2+1)$D phải quét toàn bộ khối 5D này — đẩy chi phí lên **2,978.6 GMACs** và **5,889 MB VRAM** ở 720p (gấp 2.6× GMACs và 2.2× VRAM của IFNet dù ít hơn 1.36M tham số)."

### Câu 6: Vì sao mở rộng ngữ cảnh $K=2 \to K=4$ trên IFNet chỉ tốn thêm 3.6% tham số nhưng tăng tới +1.41 dB ở Stride 8? Cách nhóm mở rộng $K=4$ có gì đặc biệt?
- **Ý Thầy kiểm tra**: Hiểu bài toán ngoại suy quỹ đạo & độ ổn định số học.
- **Trả lời (~30s)**:
  > "Thưa Thầy, với $K=2$ ($[I_0, I_1]$), mô hình chỉ có hai điểm mẫu nên về mặt vật lý chỉ ước lượng được vận tốc đều (bậc nhất), dẫn tới sai số lớn khi vật thể tăng tốc, phanh gấp hoặc rẽ cong ở Stride 8. Khi có thêm $I_{-1}$ và $I_2$, mạng tinh chỉnh có đủ 4 mốc thời gian để suy ra gia tốc bậc hai và lấy lại thông tin vùng bị che khuất đã lộ ra ở $I_{-1}$ hoặc $I_2$. Nhóm chỉ tăng thêm số kênh đặc trưng đã warp ở đầu vào U-Net tinh chỉnh (tốn đúng +0.39M = +3.6% tham số), còn trường flow về hai khung biên được ngoại suy tuyến tính $F_{t \to -1} = 2F_{t \to 0} - F_{t \to 1}$ không hề chia cho $t$ nên an toàn tuyệt đối về số học — kết quả tăng **+1.41 dB** trung bình và tới **+2.6 đến +3.0 dB** trên các clip hành động khó nhất."

### Câu 7: IFNet thắng Google FILM trên Adobe240 (+0.85 dB) nhưng lại thua FILM trên video Rubik 120 FPS (-0.54 dB PSNR). Vậy có phải IFNet bị overfit vào Adobe240 không?
- **Ý Thầy kiểm tra**: Trung thực khoa học về In-Domain vs Out-of-Domain generalization!
- **Trả lời (~30s)**:
  > "Thưa Thầy, nhóm đánh giá rất thẳng thắn điểm này trong Chương 5: trên Adobe240, IFNet có hai lợi thế là ngữ cảnh $K=4$ và khớp miền dữ liệu 240 FPS, còn Google FILM bị chấm chéo ngoài miền nên IFNet thắng +0.85 dB. Khi rời sang video tự quay Rubik 120 FPS trong nhà (hoàn toàn ngoài miền của cả hai), Google FILM nhờ được huấn luyện trên hơn **51,312 cảnh đa dạng của Vimeo-90K** (gấp ~550 lần số clip 93 của Adobe240) với gấp 3 lần tham số (34.4M) đã vượt lại +0.54 dB PSNR (33.63 so với 33.09 dB). Tuy nhiên, IFNet vẫn giữ chất lượng rất tốt — thậm chí **SSIM cao nhất (0.9083 vs 0.9065 của FILM)** và chạy **nhanh gấp 2.4 lần** — chứng tỏ mô hình tổng quát hóa tốt chứ không học vẹt, còn khoảng cách 0.54 dB chủ yếu đến từ quy mô đa dạng dữ liệu huấn luyện."

### Câu 8: Bộ lọc Static-Background Anti-Bleed Gate hoạt động thế nào để khóa bàn phím tĩnh mà không làm giật bàn tay hay bị đánh lừa bởi bóng đổ?
- **Ý Thầy kiểm tra**: Chi tiết thuật toán hậu xử lý — không phải chỉ "lấy hiệu pixel đơn giản".
- **Trả lời (~25s)**:
  > "Thưa Thầy, nếu chỉ ngưỡng hóa sai khác RGB $|I_1 - I_0|$, bóng đổ mềm của bàn tay hắt xuống bàn phím sẽ bị nhận nhầm là chuyển động và gây viền nhòe; ngược lại nếu đặt ngưỡng quá cao thì ngón tay chuyển động nhỏ sẽ bị khóa cứng gây giật. Nhóm kết hợp phân tích cấu trúc tĩnh ít nhạy ánh sáng bóng đổ (shadow-aware) với phép đóng hình thái học (morphological closing) bao quanh vùng vật thể chuyển động để tạo mặt nạ mềm khóa vùng nền tĩnh về ảnh tham chiếu. Kiểm chứng trực tiếp trên 405 khung hình 120 FPS thật cho thấy bộ lọc tăng thẳng **+0.57 dB PSNR** (32.52 → 33.09 dB) và **+0.0107 SSIM**, còn bản đồ sai khác phóng đại 10× trên vùng bàn tay gần như bằng 0."

### Câu 9: Cơ chế Scene-Cut Guard ($0.5\text{ MAD} + 0.5\text{ EMD}$) hoạt động ra sao và có giới hạn gì?
- **Ý Thầy kiểm tra**: Hiểu giới hạn của heuristic detector.
- **Trả lời (~25s)**:
  > "Thưa Thầy, nếu chỉ dùng sai khác điểm ảnh trung bình (MAD), một cú lia máy rất nhanh (camera pan) cũng có MAD lớn gây báo động giả, dù bảng màu tổng thể của cảnh gần như không đổi. Vì vậy nhóm cộng thêm khoảng cách phân phối màu tích lũy 1D (EMD trên biểu đồ màu 16 mức): cắt cảnh thật đổi cả cấu trúc lẫn phân phối màu nên $S_{\text{cut}}$ vọt từ nền `0.02–0.05` lên `0.274`. Hạn chế trung thực là với hai cảnh quay cùng điều kiện sáng ngoài trời, giá trị `0.274` thấp hơn ngưỡng mặc định `0.35` (cần hạ về `0.22`) và chưa phân biệt được hiệu ứng mờ dần (fade/dissolve) — đây chính là lý do nhóm đề xuất thay bằng bộ phân loại nhẹ ở hướng phát triển."

### Câu 10: Vì sao EMA-VFI không dùng Global Self-Attention mà dùng Shifted-Window $8 \times 8$? Và tại sao nó vẫn chậm hơn IFNet (6.2 vs 13.0 FPS)?
- **Ý Thầy kiểm tra**: Hiểu độ phức tạp Transformer trong Vision.
- **Trả lời (~25s)**:
  > "Thưa Thầy, ở độ phân giải 1080p, ngay cả khi đã giảm xuống $H/8$ ($135 \times 240 = 32,400$ token), Global Self-Attention cần tính ma trận tương quan kích thước $(32,400)^2 \approx 10^9$ phần tử cho mỗi đầu chú ý — tràn ngay 12 GB VRAM. Chia cửa sổ $8 \times 8$ giảm mỗi pixel xuống chỉ so khớp với $64 \times K = 256$ ứng viên, và dịch lưới 4 pixel ở các khối xen kẽ để thông tin truyền qua vách ô. Tuy vậy, EMA-VFI vẫn phải chạy 6 khối Transformer (4 khối ở $H/8$, 2 khối ở $H/4$) kèm phân chia/ghép cửa sổ và AdaLN cho từng mốc thời gian $t$, nên chi phí thực thi đạt 1,812 GMACs và độ trễ 640 ms (6.2 FPS) — chậm hơn gấp đôi IFNet (307 ms, 13.0 FPS)."

### Câu 11: Tại sao phải chia dữ liệu theo clip và thiết kế giao thức đánh giá 10 cửa sổ/clip × 20 clip?
- **Ý Thầy kiểm tra**: Kỷ luật thực nghiệm chống data leakage & sampling bias.
- **Trả lời (~25s)**:
  > "Thưa Thầy, hai khung hình kề nhau trong cùng một video 240 FPS giống nhau tới hơn 99%. Nếu chia ngẫu nhiên theo mẫu cửa sổ, khung thứ 100 nằm ở train còn khung thứ 101 nằm ở test sẽ làm điểm PSNR cao ảo do rò rỉ dữ liệu — nên nhóm tách tuyệt đối theo 133 thư mục clip (93/20/20). Tương tự, khi chấm test, vì mỗi clip dài 500–1,800 khung, nếu chỉ lấy 200 mẫu đầu tiên thì thực chất cả 200 mẫu rơi gọn vào đúng 1 clip duy nhất! Lấy đúng 10 cửa sổ trải đều trên đủ 20 clip bảo đảm mọi con số PSNR/SSIM/LPIPS phản ánh trung thực toàn bộ độ khó đa dạng của tập kiểm thử."

### Câu 12: Trong quá trình huấn luyện 15 epoch, so sánh giữa FLAVR và IFNet/EMA-VFI có hoàn toàn công bằng không?
- **Ý Thầy kiểm tra**: Đánh giá độ sắc sảo & trung thực về experimental fairness (đã nêu ở Bảng 4.2 & Mục 5.7 báo cáo!).
- **Trả lời (~25s)**:
  > "Thưa Thầy, nhóm giữ công bằng tối đa về dữ liệu, lịch học AdamW Cosine, hàm mất mát và kích thước batch hiệu dụng $B_{\text{eff}} = 8$ (15 epoch × 2,000 batch). Tuy nhiên, do đặc thù kiến trúc khác nhau mà nhóm đã báo cáo minh bạch ở Bảng 4.2: FLAVR sinh đồng thời cả 3 khung hình mỗi lượt nên với batch 2 × 4 bước tích lũy, nó nhìn thấy **60,000 cửa sổ** nhưng được chấm loss trên **180,000 khung hình**; trong khi IFNet và EMA-VFI lấy ngẫu nhiên 1 thời điểm $t$ mỗi mẫu (batch 4 × 2) nên nhìn thấy **120,000 cửa sổ** và chấm trên **120,000 khung hình**. Cả hai đều đã chạm vùng bão hòa ở 3 epoch cuối nên thứ hạng kiến trúc (chênh hơn 2.2 dB ở Stride 8) phản ánh đúng bản chất mô hình."

---

## 4. Bảng Tra cứu Nhanh Số liệu Chuẩn (Mọi thành viên nên nhớ 6 con số vàng)

1. **Tham số cân bằng**: `IFNet (K=4): 11.35M` · `IFNet (K=2): 10.96M` · `EMA-VFI: 10.96M` · `FLAVR: 9.99M` · `Google FILM: 34.44M`.
2. **Adobe240 Stride 8 (30→120 FPS, 20 clip = 600 khung)**: `IFNet K=4: 30.04 dB / 0.1163 LPIPS` · `FILM: 29.19 / 0.1142` · `IFNet K=2: 28.63 / 0.1253` · `FLAVR: 27.80 / 0.1748` · `EMA-VFI: 27.72 / 0.1481`.
3. **720p HD Pareto (RTX 4080)**: `IFNet K=4: 307 ms / 13.0 FPS / 2.69 GB` (`2.4×` FILM, `1.7×` FLAVR) · `IFNet K=2: 243 ms / 16.4 FPS` · `FLAVR: 535 ms / 7.5 FPS / 5.89 GB / 2,979 GMACs` · `EMA-VFI: 640 ms / 6.2 FPS` · `FILM: 728 ms / 5.5 FPS`.
4. **Ablation 1 (VGG Style FT, 3 epoch / 44 phút)**: Stride 8 `30.04 → 29.52 dB`, LPIPS `0.1163 → 0.1158`; Stride 12 LPIPS `0.1590 → 0.1575`; `λ_style = 40.0`.
5. **Ablation 2 (K=2 vs K=4 trên IFNet)**: `+3.6%` params → **`+1.41 dB`** Stride 8 (`+2.6` đến `+3.0 dB` trên clip hành động khó nhất), bước ngoặt vượt FILM.
6. **Real 120 FPS Rubik's OOD (405 khung GT thật)**: `IFNet Gate ON: 33.09 dB / SSIM 0.9083` (`+0.57 dB` so với Gate OFF `32.52 dB`, SSIM cao nhất cả 7 cấu hình); `FILM: 33.63 dB / SSIM 0.9065`.
