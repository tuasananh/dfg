# Hướng dẫn Thuyết trình 12 Phút & Phản biện Q&A — Deep Frame Generation (`dfg`)

- **Học phần**: Nhập môn Học máy và Khai phá dữ liệu (`IT3190`, Mã lớp: `175684`) — Đại học Bách khoa Hà Nội (SoICT)
- **Giảng viên hướng dẫn**: Thân Quang Khoát
- **Nhóm thực hiện**: Trần Tuấn Anh (`202416124`) · Lê Thành Trung (`202400076`) · Nguyễn Tuấn Long (`202416269`)
- **Ngày bảo vệ**: 16/12/2025 | **Hạn nộp Teams**: 23/12/2025
- **Tổng thời lượng mục tiêu**: **11 phút 00 giây** (dư đúng 1 phút đệm an toàn dưới trần 12 phút)

---

## 1. Checklist Chuẩn bị Trước Giờ Bảo vệ (5 phút trước khi lên bảng)

### 1.1 Khởi chạy 2 cửa sổ nền sẵn trên laptop RTX 4080

1. **Terminal 1 — Khởi chạy Gradio Studio (đã nạp sẵn trọng số IFNet K=4)**:
   ```bash
   uv run dfg demo --checkpoint runs/ifnet_k4_multistride/best_psnr.pt --port 7860
   ```
   Mở sẵn trình duyệt tại `http://127.0.0.1:7860`, chọn sẵn kiến trúc `IFNet (K=4)`.

2. **Terminal 2 (hoặc mở thẳng trình duyệt) — Trình chiếu Slide HTML5 tích hợp Video**:
   ```bash
   python3 -m http.server 8000
   ```
   Mở `http://127.0.0.1:8000/docs/slides/index.html` rồi nhấn phím **`F`** (toàn màn hình).
   - Phím tắt trên bản HTML5: **`←` / `→`** chuyển slide · **`Space`** phát/dừng video đang mở · **`N`** bật/tắt ghi chú thuyết trình · **`G`** mở lưới 12 slide để nhảy nhanh lúc Q&A · bấm vào đồng hồ góc dưới phải để đếm giờ 12 phút.
   - Bản dự phòng PowerPoint: `docs/slides/dfg_defense_slides.pptx` (có đầy đủ Speaker Notes).

### 1.2 Thời gian Live Demo đã đo thực tế trên RTX 4080 Laptop

| Clip tải lên Gradio | Đường dẫn tệp | Độ phân giải & Khung hình | HSV Flow OFF | HSV Flow ON | Peak VRAM | Khuyến nghị lúc bảo vệ |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Clip 1 (Chính): Xe bán tải** | `results/capstone_demo/inputs/demo1_truck_rigid_30fps.mp4` | `1280×720`, `45 → 177` khung (`1.5s → 5.9s`) | **19.9 s** | **40.8 s** | `2.74 GB` | **Ưu tiên chạy chính!** Nếu còn dư giờ bật Flow ON (~41s); nếu sát giờ tắt Flow OFF (~20s). |
| **Clip 2 (Phụ): Giải Rubik OOD** | `results/capstone_demo/demo5_rubiks120_input_30fps.mp4` | `960×540`, `136 → 541` khung (`4.5s → 18.0s`) | **28.4 s** | **61.1 s** | `1.58 GB` | Chạy nếu Thầy hỏi thêm về video tự quay OOD (nhớ **tắt** HSV Flow để chỉ tốn ~28s). |

---

## 2. Kịch bản Thuyết trình Chi tiết Theo Thời gian (11:00 tổng — Chia đều 3 thành viên)

| Phần | Thành viên | Slide | Thời lượng | Mốc đồng hồ |
| :--- | :--- | :---: | :---: | :---: |
| **Phần 1**: Đặt vấn đề, Cơ sở lý thuyết & 3 Kiến trúc | **Trần Tuấn Anh** | 1 → 4 | **3:20** | `0:00 – 3:20` |
| **Phần 2**: Huấn luyện Multi-Stride, Benchmark 720p, Trực quan & Style Ablation | **Lê Thành Trung** | 5 → 8 | **4:00** | `3:20 – 7:20` |
| **Phần 3**: Context K=2 vs K=4, Kỹ thuật thực chiến 120 FPS, Live Demo & Kết luận | **Nguyễn Tuấn Long** | 9 → 12 | **3:40** | `7:20 – 11:00` |

---

### Phần 1 — Trần Tuấn Anh (`0:00 – 3:20`)

#### Slide 1 — Trang bìa & Giới thiệu (`0:00 – 0:30` · 30 giây)
> "Em xin chào Thầy Thân Quang Khoát và các bạn. Hôm nay nhóm em gồm Trần Tuấn Anh, Lê Thành Trung và Nguyễn Tuấn Long xin trình bày bài tập lớn môn Nhập môn Học máy với đề tài **Deep Frame Generation**: nghiên cứu, tự xây dựng từ đầu và so sánh công bằng ba trường phái kiến trúc học sâu cho bài toán nội suy khung hình video 4× — tức là biến video 30 FPS thông thường thành 120 FPS quay chậm mượt mà — đồng thời đối chiếu với mô hình tiền huấn luyện Google FILM và kiểm chứng định lượng trên video 120 FPS tự quay ngoài thực tế."

#### Slide 2 — Đặt vấn đề & Động lực (`0:30 – 1:20` · 50 giây)
> "Thoạt nghe, nhiều người nghĩ tạo khung hình ở giữa chỉ cần lấy trung bình hai khung hình liền kề $(I_0 + I_1)/2$. Nhưng như hình bên trái, phép lấy trung bình hoàn toàn không tạo ra chuyển động mà chỉ sinh hai bóng ma mờ chồng lên nhau. Để tạo hiệu ứng 4× slow-motion, mô hình phải sinh đúng ba khung hình tại $t = 0.25, 0.50, 0.75$ cho mỗi khoảng, nâng tổng số khung hình từ $N$ lên $4N - 3$.
> Trong quá trình làm bài, nhóm trực tiếp đối mặt với bốn thách thức lớn: chuyển động nhanh 40 đến 80 pixel có gia tốc và quỹ đạo cong; vùng bị che khuất và mới lộ ra (occlusion); sự đánh đổi giữa điểm PSNR cao nhưng ảnh vẫn mờ; và cuối cùng là giới hạn 12 GB VRAM trên laptop kèm các lỗi thực tế như cắt cảnh đột ngột và rung nền tĩnh."

#### Slide 3 — Các khối nền tảng cốt lõi (`1:20 – 2:20` · 60 giây)
> "Các kiến trúc VFI hiện đại giải quyết bài toán này dựa trên ba trụ cột chính.
> Thứ nhất là **Optical Flow kết hợp Backward Warping**: thay vì tự vẽ lại từng pixel từ đầu, mô hình dự đoán trường chuyển động rồi kéo ngược pixel sắc nét từ $I_0$ và $I_1$ về thời điểm $t$ bằng nội suy song tuyến tính. Dùng kéo ngược vì nó điền kín mọi pixel không để lại lỗ trống và khả vi để lan truyền ngược, kết hợp mặt nạ che khuất $M_t$ để chọn đúng khung hình còn nhìn rõ vùng bị che.
> Thứ hai là ước lượng **Coarse-to-Fine**: ở ảnh gốc, một bộ lọc $3 \times 3$ rất khó nhìn xa 64 pixel; nhưng khi thu nhỏ xuống tỷ lệ $1/8$, 64 pixel chỉ còn 8 pixel nên mạng bắt hướng tổng thể rất dễ, rồi phóng gấp đôi dần qua 4 mức và chỉ sửa phần sai số dư.
> Thứ ba là mở rộng **ngữ cảnh thời gian từ $K=2$ lên $K=4$**: như biểu đồ góc dưới phải, nếu chỉ nhìn hai khung $I_0, I_1$, mô hình buộc phải nối thẳng; thêm hai khung biên $I_{-1}$ và $I_2$ giúp nắm bắt được độ cong và gia tốc chuyển động."

#### Slide 4 — Ba kiến trúc ngang tầm tham số (`2:20 – 3:20` · 60 giây)
> "Để cuộc so sánh thực sự công bằng, cả ba kiến trúc tự huấn luyện đều được nhóm cân chỉnh gọn trong cùng ngân sách từ 9.99 đến 11.35 triệu tham số và chung một chuẩn đệm biên bội số 64:
> - **FLAVR (9.99M)** đại diện cho hướng 3D CNN không dùng Optical Flow, dùng tích chập tách biệt $(2+1)$D sinh một lượt cả 3 khung hình — rất gọn về cấu trúc nhưng dễ sinh bóng ma khi chuyển động vượt tầm nhìn và tiêu tốn VRAM cao nhất do giữ tensor 5 chiều.
> - **EMA-VFI (10.96M)** đại diện cho hướng lai CNN và Transformer: chỉ tính Cross-Frame Attention trong cửa sổ $8 \times 8$ dịch chuyển 4 pixel ở tầng $H/8$ và $H/4$ để tránh tràn 12 GB VRAM, dẫn đường cho 3 tầng flow.
> - **IFNet (11.35M)** đại diện cho hướng Optical Flow tường minh 4 tỷ lệ ($1/8 \to 1/1$): nhóm tách biệt hẳn nhánh trích đặc trưng khỏi nhánh ước lượng flow và ngoại suy flow sang $I_{-1}, I_2$ bằng công thức $F_{t\to -1} = 2F_{t\to 0} - F_{t\to 1}$ không chứa phép chia cho $t$ để tránh bùng nổ số học.
> Ngoài ra, nhóm tích hợp thêm **Google FILM** (34.44M tham số, lớn gấp 3 lần, học sẵn trên hơn 51 nghìn cảnh Vimeo-90K) làm thước đo đối chiếu bên ngoài. Tiếp theo bạn Lê Thành Trung sẽ trình bày phần huấn luyện và kết quả benchmark."

---

### Phần 2 — Lê Thành Trung (`3:20 – 7:20`)

#### Slide 5 — Dữ liệu, Multi-Stride & Hàm mất mát (`3:20 – 4:15` · 55 giây)
> "Cảm ơn Tuấn Anh. Về dữ liệu, nhóm sử dụng bộ chuẩn thực tế **Adobe240-fps** gồm 133 clip và 124,139 khung hình, phân tách tuyệt đối theo từng clip (93 train, 20 val, 20 test) để tuyệt đối không rò rỉ dữ liệu. Một kinh nghiệm thực tế đáng nhớ là đợt chạy đầu nhóm vô tình giải nén nhầm nhánh 30 FPS khiến cả ba mô hình kẹt PSNR quanh 23 dB; sau khi kiểm tra từng khung hình và chuyển về luồng 240 FPS gốc, điểm lập tức tăng vọt hơn 12 dB.
> Để mô hình chạy tốt trên video 30 FPS và 20 FPS ngoài đời thay vì chỉ quen 60 FPS, nhóm dùng chiến lược **Multi-Stride Training** với đồng thời 4 bước nhảy 4, 8, 12 và 16 trên vùng cắt $384 \times 384$, chạy AMP `bfloat16` với kích thước batch hiệu dụng bằng 8 trong 15 epoch. Hàm mất mát tính ở `float32` gồm Charbonnier, Laplacian Pyramid 4 mức và VGG LPIPS. Như đồ thị bên phải, cả bốn mô hình đều hội tụ êm, trong đó IFNet ($K=4$) dẫn đầu với 36.42 dB trên tập kiểm định chỉ sau 4 giờ huấn luyện."

#### Slide 6 — Kết quả Benchmark chính & Biên Pareto 720p HD (`4:15 – 5:25` · 70 giây)
> "Để tránh đánh giá lệch vào một vài clip đầu danh sách, nhóm lấy đúng 10 cửa sổ trải đều trên mỗi clip trong đủ 20 clip kiểm thử chưa từng thấy — tức 200 khoảng hay 600 khung hình cho mỗi mức stride.
> Bảng số liệu và hai đồ thị cho thấy ba phát hiện cốt lõi:
> Thứ nhất, **IFNet ($K=4$)** vượt trội toàn diện nhóm tự huấn luyện: đạt **30.04 dB** ở Stride 8, bỏ xa FLAVR (27.80 dB) và EMA-VFI (27.72 dB) hơn 2.2 dB, đồng thời nhỉnh hơn cả Google FILM 34.4M ở PSNR (+0.85 dB), SSIM và Temporal Flicker. Tuy nhiên, FILM vẫn giữ chỉ số thị giác LPIPS tốt nhất (0.1142 so với 0.1163).
> Thứ hai, **ít tham số không có nghĩa là chạy nhanh**: FLAVR nhẹ tham số nhất (9.99M) nhưng lại tốn tới gần **3,000 GMACs** và **5.89 GB VRAM** ở 720p do tích chập 3D, đồng thời LPIPS vọt hơn gấp đôi lên 0.2340 ở Stride 12.
> Thứ ba, trên biểu đồ Pareto góc dưới phải, họ IFNet thống trị rõ rệt: bản $K=2$ nhanh nhất ở 16.4 FPS, còn bản $K=4$ đạt **13.0 FPS** ở 720p — **nhanh gấp 2.4 lần FILM và 1.7 lần FLAVR** với chỉ **2.69 GB VRAM**."

#### Slide 7 — So sánh trực quan & Video Demo 2×2 (`5:25 – 6:25` · 60 giây)
> *(Thao tác HTML5: chỉ vào ảnh phóng đại 10 giây, sau đó bấm nhanh tab `▶ Xe bán tải 2×2 Grid` khoảng 8 giây và `▶ Người đi xe đạp 2×2` khoảng 10 giây)*
> "Nhìn trực tiếp vào ảnh phóng đại vùng chuyển động mạnh nhất ở Stride 8 và video lưới 2×2:
> Ở cảnh **xe bán tải** chuyển động cứng, IFNet đạt tới **22.88 dB**, bỏ xa FILM (16.35 dB) và giữ sắc nét từng chi tiết lưới tản nhiệt, đèn pha sát ảnh thật.
> Ở cảnh khó nhất là **người đi xe đạp** chạy nhanh: FLAVR hoàn toàn vỡ thành bóng ma (15.76 dB); IFNet đặt đúng vị trí thân xe và người, nhưng khi soi kỹ so với FILM (18.21 dB) thì tay lái và nếp áo của IFNet vẫn hơi mềm hơn. Câu hỏi rất thú vị đặt ra là: độ mờ này do Adobe240 nhỏ hay do hàm mất mát Charbonnier/L1 đang ép mạng lấy trung bình?"

#### Slide 8 — Ablation 1: Tinh chỉnh VGG-16 Gram Style Loss (`6:25 – 7:20` · 55 giây)
> *(Thao tác HTML5: có thể bấm nhanh tab `▶ Video Style Ablation` ~8 giây nếu dư nhịp)*
> "Để kiểm chứng thẳng giả thuyết đó, nhóm giữ nguyên 100% 93 clip Adobe240 cũ, chỉ lấy trọng số IFNet vừa huấn luyện xong và tinh chỉnh thêm đúng **3 epoch (44 phút)** với duy nhất một thay đổi: bật **VGG-16 Gram-Matrix Style Loss** với trọng số $\lambda_{\text{style}} = 40$ (được cân chỉnh theo tỷ lệ độ lớn thực đo so với Charbonnier) và nâng LPIPS lên 0.25.
> Kết quả cực kỳ ấn tượng: nhìn vào hàng trên, đôi tay nắm ghi-đông, phuộc xe và nếp áo người đi xe đạp lập tức sắc lên rõ rệt, gần như bắt kịp FILM, trong khi xe bán tải vẫn giữ ưu thế vượt trội. Về định lượng, LPIPS cải thiện ở cả Stride 8 và Stride 12, đổi lại PSNR giảm nhẹ khoảng 0.5 dB (xuống 29.52 dB, vẫn cao hơn FILM 29.19 dB) — minh họa đúng sách giáo khoa định lý **Perception–Distortion Tradeoff**. Tiếp theo bạn Nguyễn Tuấn Long sẽ trình bày Ablation 2, kiểm thử 120 FPS thực tế và Demo trực tiếp."

---

### Phần 3 — Nguyễn Tuấn Long (`7:20 – 11:00`)

#### Slide 9 — Ablation 2: Ngữ cảnh K=2 vs K=4 trên IFNet (`7:20 – 8:15` · 55 giây)
> "Cảm ơn Trung. Ở thí nghiệm đối chứng thứ hai, nhóm huấn luyện thêm bản **IFNet ($K=2$, 10.96M)** trên đúng cùng cấu hình 15 epoch để đo chính xác giá trị của hai khung hình biên ngoài $[I_{-1}, I_2]$.
> Chi phí đánh đổi rất nhỏ: chỉ tăng **+3.6% tham số** (+0.39M) và thêm 339 MB VRAM. Nhưng hiệu quả ở chuyển động khó lại vượt xa kỳ vọng: ở Stride 8, PSNR bật lên tới **+1.41 dB** (từ 28.63 lên 30.04 dB), SSIM tăng +0.0337. Trên đồ thị 20 clip bên phải, ở các clip hành động khó nhất phía bên trái, $K=4$ giúp tăng vọt từ **+2.6 đến hơn +3.0 dB**.
> Điểm rất đáng chú ý: ngay cả ở $K=2$, IFNet đã vượt cả FLAVR lẫn EMA-VFI chạy $K=4$ (khẳng định lợi thế kiến trúc Optical Flow); nhưng chính bước mở rộng lên $K=4$ là điểm ngoặt giúp IFNet **vượt qua mô hình Google FILM 34.4M**."

#### Slide 10 — Kỹ thuật Thực chiến & Kiểm thử Ngoài miền 120 FPS (`8:15 – 9:25` · 70 giây)
> *(Thao tác HTML5: bấm tab `▶ 120 FPS GT vs IFNet` hoặc `▶ Gate OFF vs ON` ~12 giây)*
> "Để chạy ổn định trên video thực tế mọi độ phân giải, nhóm hoàn thiện đường ống 5 bước: đọc luồng FFmpeg RAM hằng số, **Scene-Cut Guard** chặn bóng ma cắt cảnh, chia ô Raised-Cosine 768 pixel không lộ đường nối, và đặc biệt là bộ lọc **Static-Background Anti-Bleed Gate**.
> Nhằm trả lời thẳng thắn câu hỏi liệu mô hình có chỉ mạnh trong miền Adobe240 hay không, nhóm tự quay một video giải Rubik tốc độ cao ở chuẩn **120 FPS gốc bằng iPhone 11 Pro** đặt phía trên bàn phím cơ. Nhóm chủ động bỏ đi đúng 75% khung hình xuống 30 FPS rồi nội suy ngược 405 khung hình và chấm thẳng với 405 khung hình thật của camera.
> Số liệu mang lại bằng chứng cực kỳ thuyết phục: chỉ riêng việc bật **Anti-Bleed Gate** giúp IFNet tăng thẳng **+0.57 dB PSNR** (từ 32.52 lên **33.09 dB**) và đạt **SSIM 0.9083 cao nhất toàn bộ 7 cấu hình — vượt cả FILM**, khóa sắc nét từng phím chữ trên bàn phím mà không hề làm giật ngón tay. Nhóm cũng ghi nhận rất trung thực: khi rời Adobe240 sang bối cảnh trong nhà mới, FILM nhỉnh hơn +0.54 dB PSNR nhờ được học trên hơn 51 nghìn cảnh Vimeo-90K."

#### Slide 11 — Live Demo Trực tiếp (`9:25 – 10:15` · 50 giây)
> *(Thao tác: Alt+Tab sang cửa sổ Gradio `http://127.0.0.1:7860`, nạp `demo1_truck_rigid_30fps.mp4`, nhấn chạy — tắt HSV Flow để xong trong ~20 giây, hoặc bật Flow nếu còn dư nhịp; trong lúc GPU chạy 20 giây, giải thích trực tiếp)*
> "Bây giờ em xin chạy trực tiếp giao diện Gradio trên laptop RTX 4080 với trọng số IFNet ($K=4$). Em nạp đoạn clip xe bán tải 720p 30 FPS dài 1.5 giây (45 khung hình). Trong khoảng 20 giây, GPU xử lý toàn bộ 44 khoảng nội suy ở `bfloat16` với đỉnh bộ nhớ chỉ ~2.74 GB VRAM, xuất ra đúng **177 khung hình** theo chuẩn $4N - 3$, 0 báo động giả cắt cảnh, kéo mượt video sang gần 6 giây slow-motion 4×."
> *(Phát video kết quả vừa sinh ra 5–6 giây rồi quay lại Slide 12 chốt bài).*

#### Slide 12 — Kết luận, Hạn chế & Hướng phát triển (`10:15 – 11:00` · 45 giây)
> "Khép lại phần trình bày, nhóm đúc kết bốn đóng góp chính: so sánh công bằng ba trường phái kiến trúc ngang tầm tham số; khẳng định IFNet ($K=4$) dẫn đầu biên Pareto ở 720p HD (30.04 dB, 13.0 FPS, 2.69 GB VRAM); ba thí nghiệm kiểm chứng định lượng rất rõ ràng về $K=4$, Style Loss và kiểm thử 120 FPS ngoài miền; cùng hệ thống xử lý video thực tế hoàn chỉnh.
> Nhóm cũng thẳng thắn nhìn nhận các hạn chế hiện tại — chủ yếu là quy mô 93 clip của Adobe240 còn nhỏ so với Vimeo-90K, ca vật thể cực mảnh ở Stride 12 và ngưỡng cắt cảnh cố định — từ đó đề xuất hướng phát triển tiếp theo là tiền huấn luyện trên Vimeo-90K kết hợp Style Loss, mở rộng tháp flow lên mức $1/16$ và tăng tốc TensorRT FP16 để vượt 30 FPS thời gian thực.
> Em xin thay mặt nhóm cảm ơn Thầy Thân Quang Khoát và Hội đồng đã lắng nghe. Nhóm rất mong nhận được câu hỏi và góp ý của Thầy ạ!"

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
