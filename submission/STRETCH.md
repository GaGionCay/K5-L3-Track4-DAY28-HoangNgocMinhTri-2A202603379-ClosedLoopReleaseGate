# Phần mở rộng (Stretch) · Lab Day 28 (`t4d28`)

Mọi số dưới đây do các script trong `stretch/` sinh ra và có thể chạy lại. Seed cố định; nếu một giả thuyết không được số đo ủng hộ thì ghi rõ như vậy.

## ST1 · Bootstrap theo cụm cảnh so với bootstrap theo lượt

- Mã: `stretch/cluster_bootstrap.py` (chạy `.\.venv\Scripts\python stretch\cluster_bootstrap.py --sweep 20`). Tái dùng `starter.diagnosis.scene_cluster_bootstrap_ci` (CP4) và `wilson_interval`; bootstrap theo lượt tự viết trong script. `n_boot = 2000`, `seed = 13`, 60 kịch bản trong 15 cụm (mỗi cụm 4 kịch bản, theo `cluster_id`).

**Dữ liệu MSHV của bạn (độ rộng khoảng 95 %):**

| Ứng viên | k/n | Wilson | Episode-bootstrap | Cluster-bootstrap | Rộng: Wilson / Episode / Cluster |
|---|---|---|---|---|---|
| `v1` | 51/60 | [0,739; 0,919] | [0,750; 0,933] | [0,700; 0,967] | 0,180 / 0,183 / **0,267** |
| `v2_monolith` | 34/60 | [0,441; 0,684] | [0,433; 0,683] | [0,450; 0,700] | 0,243 / 0,250 / 0,250 |
| `v2_staged_patch` | 59/60 | [0,911; 0,997] | [0,950; 1,000] | [0,950; 1,000] | 0,086 / 0,050 / 0,050 |

**Quét 20 bộ dữ liệu sinh thêm (seed 1–20 × 3 ứng viên = 60 khoảng, 59 khoảng có độ rộng episode > 0):**

- Độ rộng trung bình: Wilson 0,155; Episode 0,145; Cluster 0,157. Tỷ số cluster/episode: trung bình 1,06, trung vị 1,00.
- Khoảng cluster rộng bằng hoặc hơn khoảng episode ở 86 % số khoảng.

**Kết luận (trung thực):**

1. Hướng của kỳ vọng đúng nhưng **độ lớn nhỏ**: khoảng theo cụm hiếm khi hẹp hơn khoảng theo lượt, nhưng chỉ rộng hơn trung bình khoảng 6 %. Trường hợp rõ nhất là `v1` trên dữ liệu của bạn: 0,267 so với 0,183 (gấp ~1,46 lần). Với `v2_monolith` hai độ rộng gần như bằng nhau.
2. Lý do hợp lý (suy luận, chưa kiểm định riêng): trong dữ liệu mô phỏng này các kịch bản cùng cụm chỉ tương quan yếu, nên bỏ qua cấu trúc cụm ít làm khoảng tin cậy hẹp giả tạo. Dữ liệu thật với các cửa sổ liên tiếp trong cùng một đoạn phố có thể khác; đây không phải bằng chứng rằng bootstrap theo cụm là thừa.
3. Với `v2_staged_patch` (59/60) cả hai bootstrap thoái hoá về [0,95; 1,00] (hẹp hơn Wilson 0,086): bootstrap phân vị không thể vượt ra ngoài các giá trị đã quan sát, nên gần mức 100 % nó **quá tự tin**. Cận dưới Wilson 0,911 là con số đáng tin hơn cận 0,95.
4. Cận dưới Wilson của `v1` (0,739) và `v2_staged_patch` (0,911) cách xa nhau ở mọi phương pháp, nên kết luận "bản vá tốt hơn `v1`" không đổi dù dùng phương pháp nào.

## ST2 · Săn kịch bản thất bại hiếm bằng CEM

- Mã: `stretch/cem_hunter.py` (chạy `.\.venv\Scripts\python stretch\cem_hunter.py --planner PercMLP_plus --repeat 20`).
- Thiết lập: không gian `(v_init, gap_cut, extra_delay_s)` với `v_init ∈ [1,4; 2,0]`, `gap_cut ∈ [0,6; 3,6]`, `t_cut = 2,0`, `v_lead = 0,05`. Thất bại = va chạm HOẶC `min_ttc < 0,4 s`. CEM: 6 vòng × 20 mẫu, giữ 25 % elite, làm mượt 0,7, sàn độ lệch chuẩn 5 % bề rộng miền, cắt vào miền. Mọi lượt gọi đi qua một lớp bọc đếm và chặn: **`call_count == 120`** (kiểm bằng `assert` cho cả CEM và Monte Carlo ở mọi seed); chạy lại cùng seed cho kết quả giống hệt (đã kiểm: `tất định ... True`).

**Số thất bại trong 120 lượt, trung bình qua 20 seed độc lập (min–max):**

| Dải `extra_delay_s` | CEM | Monte Carlo đều | CEM hơn MC |
|---|---|---|---|
| 0–0,2 s (`PercMLP_plus`) | 84,0 (72–96) | 20,1 (11–26) | 20/20 seed |
| 0,4–0,8 s (`PercMLP_plus`) | 107,3 (103–113) | 68,5 (60–79) | 20/20 seed |
| cả hai dải (`PercMLP`) | 120 | 120 | hoà (mọi mẫu đều thất bại) |

**Đọc kết quả cho đúng (không nên đọc là "CEM giỏi hơn 4 lần"):**

- Vùng thất bại **không hiếm** ở miền này (Monte Carlo đã trúng khoảng 17 % số lượt trong dải 0–0,2 s). CEM thắng về *số lượt trúng* chủ yếu vì nó dồn mẫu vào vùng đã trúng, tức nhiều lần thất bại gần như trùng nhau, chứ không phải vì nó khám phá được nhiều dạng lỗi khác nhau.
- Số lượt gọi đến thất bại đầu tiên gần như bằng nhau (CEM 5,7 so với MC 6,1 ở dải 0–0,2 s; 1,7 so với 1,8 ở dải 0,4–0,8 s), nên không có bằng chứng CEM tìm được lỗi *đầu tiên* nhanh hơn. Tôi không kiểm chứng câu "nhanh gấp 5 lần quét lưới đều" trong `RUBRIC.md`.
- `PercMLP` thất bại ở 100 % mẫu trong cả hai dải nên phép so sánh vô nghĩa với nó.

**Về ảnh hưởng của độ trễ (đúng như `docs/STRETCH.md` cảnh báo, nhưng có sắc thái):** bảng `min_ttc` của `PercMLP_plus` tại `v_init = 1,85` (C = va chạm), in bởi `delay_sensitivity` trong cùng script:

| gap \ trễ (s) | 0 | 0,1 | 0,2 | 0,4 | 0,6 | 0,8 |
|---|---|---|---|---|---|---|
| 1,2 m | 0,58 | 0,45 | 0,28 | C | C | C |
| 1,4 m | 0,71 | 0,60 | 0,48 | C | C | C |
| 1,8 m | 0,95 | 0,84 | 0,73 | 0,48 | C | C |
| 2,4 m | 1,27 | 1,16 | 1,04 | 0,80 | 0,53 | 0,13 |

- Trong dải ≤ 0,2 s, trễ **có** làm `min_ttc` giảm đều (ví dụ 0,71 → 0,48 s ở gap 1,4 m), nhưng gần như không gây va chạm ở gap ≥ 1,4 m; ở dải này lỗi do khoảng hở nhỏ quyết định (tâm CEM trôi về `gap_cut ≈ 0,82` và về cận trên của trễ, 0,177).
- Ở khoảng hở ≥ 1,4 m, 400 mẫu với trễ ~ U[0; 0,8]: thất bại khi trễ < 0,4 s là **1/196**, khi trễ ≥ 0,4 s là **83/204**. Vậy trễ truyền lệnh chỉ thực sự gây lỗi từ cỡ 0,4 s trở lên, khớp với lưu ý ở `BENCHMARK.md`; dải mở rộng 0,4–0,8 s là nơi CEM có ý nghĩa nhất (tâm CEM trôi tới `extra_delay_s ≈ 0,66`).

## Công cụ phụ trợ (không tính điểm stretch)

- `stretch/robustness_sweep.py`: sinh 20 bộ dữ liệu (seed 1–20) bằng `data/generate.py` (không đụng `MSHV.txt`) và chạy `run.py all --data` trong một bản sao tạm của repo; script băm `results/` của repo chính trước và sau để chứng minh không bị ghi. Kết quả: 20/20 chạy không lỗi; nút thắt Oracle khớp nhãn sinh dữ liệu 20/20 (10 `perception`, 10 `planner`); trường thiếu trong manifest tìm đúng 20/20. Hạn chế: quyết định cổng giống nhau ở mọi seed (ROLLBACK / HOLD / PROMOTE) vì bộ sinh luôn đặt `v2_staged_patch` là gói thắng, nên quét này không phân biệt được cổng của tôi với một cổng hard-code; việc đó do `stretch/tests` đảm nhiệm.
- `stretch/tests/test_edge_cases.py` (33 test, `pytest -m stretch`): ca biên và bất biến cho cả 5 tệp `starter/`. Kiểm tra độ nhạy: đưa lại từng lỗi B1–B4 vào một bản sao tạm của `starter/` thì mỗi lỗi bị đúng một test bắt. Một test ban đầu thất bại vì sai số thực (cận trên Wilson khi `k = n` là 0,9999999999999999 chứ không phải đúng 1); tôi nới dung sai của test chứ không sửa `starter/`.
- `stretch/report_numbers.py`: chỉ đọc `results/*.json`, in các số theo thứ tự ô của `REPORT.md` và cảnh báo ứng viên có R2/R3 khác số đo CP1 (dấu hiệu giá trị `*_override`).
- `stretch/stress_policy.py`, `stretch/tune_policy.py`: bộ thử tải và tìm tham số cho `safe_policy_action`.
