# platokey-lab

Kiểm chứng chính xác ánh xạ affine kiểu Plato's Key — centering + căn
chỉnh trực giao + co giãn đều, tức một phép đồng dạng `y = s·Q·x + b`
với `Q` trực giao — theo hướng của bài "Plato's Key: The Shared
Geometry of Language Models" (arXiv:2612.33762, nộp 21/12/2026). Chỉ
đọc abstract nên đây là tái dựng tường minh, không phải tái lập
code/số liệu của tác giả: đám điểm hữu tỉ `Fraction`, quay hữu tỉ
(tích các phép quay Givens Pythagore), khớp affine/ridge chính xác
bằng phương trình chuẩn hữu tỉ, khớp similarity kiểu Umeyama bằng
float (centering + thừa số cực trực giao + co giãn đều), và độ chính
xác chuyển nearest-neighbour với khoảng cách bình phương chính xác.
Thư viện chuẩn thuần, không phụ thuộc ngoài.

Bài báo công bố (chưa tái lập ở đây): trên 12 LLM, ánh xạ giữ trung vị
72,5% độ chính xác chuyển trong cùng mô hình, ngang ridge/MLP, và hợp
thành A→B→C đạt 97,9% của A→C trực tiếp. Lab này hỏi phần hình học
thuần tuý bên dưới các con số đó: khi nào ánh xạ khôi phục được chính
xác, ràng buộc đồng dạng mua được gì so với affine/ridge tự do, và nó
gãy ở đâu.

## Phát hiện chính (benchmark 8 bảng, test 16 ca)

- **Ngưỡng neo là d+1, và gãy theo hai kiểu khác nhau.** Không nhiễu,
  d+1 neo khôi phục chính xác tuyệt đối (relMSE 0) mọi d=2..5, cả
  affine lẫn similarity. Với đúng d neo, affine suy biến 15/15 (thiếu
  hạng), còn similarity vẫn "khớp" được nhưng chọn nhánh phản xạ sai:
  relMSE 0,018 (d=3), 0,835 (d=4), 0,165 (d=5) — ngoại lệ d=2, nơi 2
  neo xác định duy nhất phép đồng dạng. Khớp được không có nghĩa là
  đúng nhánh.
- **Ràng buộc đồng dạng là một prior mạnh khi ít neo có nhiễu.** d=4,
  nhiễu ±2/8: tại k=5 neo, relMSE trung vị similarity 0,0047 so affine
  tự do 0,117 (gấp ~25 lần) và ridge(1/2) 0,127 — ridge co về 0 là
  prior sai hướng, tệ hơn cả affine không phạt ở mọi k thử. Khoảng
  cách thu hẹp theo k nhưng similarity vẫn thắng ở k=40 (0,00006 so
  0,00010): số tham số d(d−1)/2+1+d so d²+d.
- **Dị hướng là giá phải trả, nhưng NN tha thứ hơn MSE.** Ánh xạ thật
  kéo một trục hệ số κ: relMSE similarity 0,035 (κ=1,5), 0,102 (κ=2),
  0,413 (κ=5) trong khi affine vẫn 0 chính xác. Nhưng độ chính xác NN
  gần như không đổi tới κ=2 (0,878 so within-model 0,886), κ=5 còn
  0,830/0,886 ≈ 94% giữ lại; ở κ≤1,5 similarity còn hơi vượt
  within-model (0,894 so 0,889) nhờ chính quy hoá. MSE phơi bày dị
  hướng sớm hơn nhiều so với nhiệm vụ hạ nguồn — một phần lý do ánh xạ
  đơn giản "ngang ridge/MLP" trên accuracy dù thua xa trên MSE.
- **Centering là thành phần quan trọng nhất, orthogonality là rẻ
  nhất.** Bỏ centering: relMSE 1,36 (tệ hơn đoán centroid). Bỏ co giãn
  đều: 0,111. Bỏ trực giao (least squares có centering): vẫn chính xác
  khi không nhiễu — trực giao không mua độ khớp, nó mua độ bền khi ít
  neo/nhiễu (bảng 2) và hình học neo xấu (bảng 6).
- **Hợp thành chính xác không nhiễu, cộng dồn sai số khi có nhiễu.**
  Hợp thành hai phép đồng dạng là phép đồng dạng, s² nhân nhau chính
  xác. Nhưng khớp từng chặng từ neo nhiễu rồi hợp thành tệ hơn khớp
  trực tiếp A→C từ 2,1–7,6 lần relMSE ở mọi cấu hình thử (k=6..20,
  nhiễu 1–2): mỗi chặng khớp lại là một lần cộng nhiễu ước lượng, và
  không có cơ chế nào trong dạng đóng tự triệt tiêu chúng. Con số
  97,9% của bài báo là trên accuracy, nơi khe này bị nén mạnh (bảng 3).
- **Hình học neo: similarity bền, affine nổ.** Ép tọa độ cuối của neo
  hệ số ε=1→1/8 (k=12, nhiễu 2): relMSE similarity đứng yên quanh
  0,0009–0,0018, affine leo 0,0021→0,0214. Tại ε=0 cả hai đều suy biến
  25/25.
- **Chọn neo theo thể tích thắng ngẫu nhiên ~2 lần.** Từ pool 60, chọn
  greedy max-volume (định thức Gram đã centering) cho relMSE khoảng
  một nửa chọn ngẫu nhiên ở k=6/8/12 (0,00092/0,00080/0,00079 so
  0,00206/0,00194/0,00158); farthest-point nằm giữa. Neo là tài nguyên
  thiết kế được, không phải dữ kiện cho sẵn.
- **Nguồn suy biến hạng: mơ hồ phản xạ có công thức đóng.** Neo nằm
  trong một siêu phẳng thì có hai phép đồng dạng chính xác trùng nhau
  trên siêu phẳng, và tại khoảng cách h ngoài siêu phẳng khoảng cách
  bình phương giữa hai ảnh đúng bằng (2hs)² — kiểm chứng chính xác
  h=0, 1/2, 1, 2. Không thuật toán khớp nào phân biệt được từ neo; chỉ
  dữ kiện ngoài siêu phẳng mới phá được mơ hồ. Đây là dạng thu nhỏ của
  rủi ro khi biểu diễn nguồn sống gần một không gian con.

## Chạy

```bash
python3 -m unittest discover -s tests   # 16 test
python3 -m benchmarks.bench             # 8 bảng, ~22 giây
```

relMSE = MSE chia cho phương sai đích quanh centroid (1,0 = tệ như
đoán centroid). Mọi bảng xác định theo seed cố định.

## English summary

Exact-rational miniature of a Plato's-Key-style similarity map
(centering + orthogonal alignment + uniform scaling, arXiv:2612.33762,
abstract only). Rational rotations and Fraction point clouds make the
true map exactly recoverable from d+1 anchors; with d anchors the
affine fit is singular and the similarity fit silently picks the wrong
reflection branch (except d=2). Under anchor noise the similarity
constraint beats free affine by ~25x at k=5 (d=4) and ridge-to-zero is
worse than both. Anisotropy kappa=5 costs relMSE 0.41 yet keeps ~94%
of within-model NN accuracy. Noisy composition A->B->C is 2-8x worse
in relMSE than direct A->C. Max-volume anchor selection halves error
vs random. Hyperplane anchors leave an exact reflection ambiguity with
squared gap (2hs)^2. Standard library only; 16 tests, 8 benchmark
tables.

## Giấy phép

MIT — xem `LICENSE`.
