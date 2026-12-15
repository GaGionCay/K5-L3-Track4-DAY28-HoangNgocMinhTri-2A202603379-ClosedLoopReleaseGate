# Phản tư và khai báo sử dụng AI · Lab Day 28 (Buổi 13)

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (mô hình Claude Sonnet 5.5) chạy trong VS Code, theo yêu cầu từng bước của tôi.
- Mục đích sử dụng: đọc và tóm tắt cấu trúc repo; cài đặt các hàm trong 5 tệp `starter/` và sửa 4 lỗi B1–B4; viết hàm thử thách mở `safe_policy_action` cùng bộ thử tải `stretch/stress_policy.py` và `stretch/tune_policy.py`; soạn 5 dự đoán ban đầu và nháp `REPORT.md`/`REFLECTION.md` từ các số trong `results/*.json`. Tôi là người chạy lệnh, yêu cầu và duyệt kết quả. Cần lưu ý trung thực: 5 dự đoán ở mục 1 của báo cáo do AI soạn theo yêu cầu của tôi dựa trên đọc mã `lib/sim.py` và tài liệu, trước khi chạy `run.py all`; không phải dự đoán độc lập hoàn toàn từ trực giác của riêng tôi.

## 2. Kiểm chứng độc lập

- **Tính lại bằng mã riêng, không dùng `starter/`:** viết lại công thức Wilson và `1 − 0,05^(1/n)` trong một đoạn Python tách biệt: Wilson 59/60 = [0,9114; 0,9971] và 51/60 = [0,7389; 0,9190] khớp đúng `results/cp4_diagnosis.json`; `p_max(30)` = 0,09503 khớp 0,095034; số lượt tối thiểu để chứng minh va chạm < 1 % ở mức 95 % là ⌈ln 0,05 / ln 0,99⌉ = 299.
- **Một dự đoán sai được số đo bắt lại:** dự đoán số 5 (do AI soạn) cho rằng L2 vòng hở của `PercMLP_plus` sẽ kém hơn `PercMLP`; kết quả thật là tốt hơn (0,591 so với 0,871 m). Tôi kiểm tra nguyên nhân bằng cách tách sai số theo cửa sổ có/không có vật cản và đo sai số có dấu ở mốc 3 s: toàn bộ chênh lệch nằm ở 60 cửa sổ có vật cản (`PercMLP` đi xa hơn người lái +1,57 m, `PercMLP_plus` +0,76 m); cửa sổ đường trống như nhau (0,348 và 0,351 m). Báo cáo ghi rõ dự đoán này sai và lý do.
- **Phát hiện bằng chứng của cổng chỉ là giá trị ghi sẵn:** đọc `data/my_data/candidates.json` thấy R2 và R3 của `v2_staged_patch` đến từ `frame_drop_rate_override` = 0,005 và `min_slice_delta_override` = −0,005 chứ không đo từ log; vì vậy báo cáo gọi quyết định PROMOTE là có điều kiện.
- **Kiểm thử:** `run.py check CP1`–`CP5` đạt; `python evaluate.py` cho 70,0/70 trên P1, P2 (chỉ là bản xem trước công khai, không phải điểm ẩn H1–H5/E1–E5).
- **Thử tải `safe_policy_action` trên dữ liệu không dùng để chọn tham số:** tham số được random-search trên bộ A (seed 101) rồi so trên các bộ chưa thấy (seed 202, 303, 404, 777). Trên seed 303: mặc định 11,54/15 → đã tune 12,38/15; trên seed 777 (600 kịch bản): va chạm 0,7 %, 12,13/15, so với 67,7 % va chạm của `PercMLP` gốc và 0,21/15 của bộ điều khiển đi bò 0,5 m/s (bị trừ vì tiến độ thấp). Ca biên có vật cản đứng yên cách 1,4 m, trễ 0,4 s, đường ướt vẫn va chạm; tôi coi đó là ca không thể tránh về mặt vật lý (đi mù 0,8 m rồi cần phanh ~3,3 m/s²). Đây là điểm của bộ thử tải tự dựng, KHÔNG phải điểm thật trên gói E1–E5, vốn chưa được phát.
