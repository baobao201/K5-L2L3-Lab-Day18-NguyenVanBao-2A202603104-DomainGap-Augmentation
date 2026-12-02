# Báo cáo Day 18

Mã số: 2A202603104

Link fork GitHub: https://github.com/baobao201/K5-L2L3-Lab-Day18-NguyenVanBao-2A202603104-DomainGap-Augmentation

Nơi train và thiết bị (CPU/GPU): Windows, GPU NVIDIA GeForce GTX 1650 4 GB, PyTorch CUDA 12.6, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

Lệnh `labels` ghi nhận trên 24 ảnh `test_real` có 127 box giữ nguyên, 0 chỉnh, 4 thêm và 16 xóa. Trên 30 ảnh `real_train` có 145 box giữ nguyên, 0 chỉnh, 13 thêm và 32 xóa. Hai tập sau rà lần lượt có 106 car và 25 person, 144 car và 14 person. Tập `test_real` được dùng để so cấu hình.

Ở `r018.jpg`, người bên trái đang đạp xe nên đã bỏ box `person`. Ở `r019.jpg`, vùng sáng sát mép dưới là nắp ca-pô của xe ghi hình nên đã bỏ box `car`. Ở `r058.jpg`, người đi bộ đi sát nhau và vùng đầu bị che. Phần thân và chân còn thấy được giúp tách từng người. Khi nới một box vốn chỉ ôm phần chân, IoU với box cũ thấp hơn 0,5 nên công cụ thống kê thao tác đó thành một lần xóa và một lần thêm. [Soát nhãn tập thật để so cấu hình](results/test_labels.jpg) · [Soát nhãn tập train](results/train_labels.jpg)

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.8 | 64.5 | 27.0 | 74.8 |
| synth_only | 34.5 | 49.5 | 19.5 | 99.8 |

Với `synth_only`, AP50 giảm từ 99,8 trên ảnh CARLA xuống 34,5 trên ảnh thật, chênh 65,3 điểm. Trong `r015.jpg`, một người đi bộ sát nhóm người ở vỉa hè trái có box khoảng 13 × 30 pixel và nằm trong bóng râm. Ở ngưỡng tin cậy 0,25, lượt này bỏ sót cả nhóm. Trong `g001.jpg`, người đi bộ xuất hiện tách khỏi xe và có đường viền rõ trên nền mặt đường. Diện tích box `person` trung vị là 598 px² trên `test_real` và 2.298 px² trên `test_synth`. Khác biệt về kích thước, bóng râm và độ che khuất là các yếu tố có thể góp phần tạo ra khoảng cách quan sát được. [Ảnh bỏ sót của synth_only](results/synth_only_misses.jpg) · [Ảnh CARLA g001](data/images/test_synth/g001.jpg)

## 3. Quá trình thử nghiệm

Cả bốn lượt trộn đều dùng 30 ảnh thật đã rà và lọc CARLA theo `night=0` để giữ ảnh ban ngày. Sau lọc có 224 ảnh hợp lệ. Lấy mẫu bằng seed 0 nên danh sách 100 ảnh là tập con của danh sách 200 ảnh và giống nhau qua ba lượt dùng 100 ảnh. Hai mẫu giữ lần lượt 44 và 96 ảnh mưa theo metadata. Cố định kích thước 480, freeze 10 và mục tiêu 400 bước. Do làm tròn lên theo epoch, các lượt trộn 200 và 100 ảnh lần lượt chạy 406 và 408 batch.

- `mix_day_200` kiểm tra giả thuyết thêm xe và người mô phỏng có thể bù cho kích thước nhỏ của tập train thật. Với 200 ảnh CARLA, AP50 thật lên 51,2, hơn `real_only` 5,4 điểm. Bước tiếp theo giảm lượng CARLA để xem tỷ lệ ảnh thật cao hơn có lợi hơn cho ảnh thật hay không. [Batch trộn 200](results/mix_day_200_batch.jpg)
- `mix_day_100` chỉ giảm số ảnh CARLA từ 200 xuống 100. AP50 chung còn 50,1. AP50 của `person` lên từ 32,0 đến 35,9, còn của `car` giảm từ 70,4 xuống 64,3. Giữ danh sách 100 ảnh cho phép đo riêng tác động của lật ngang trên cùng dữ liệu. [Batch trộn 100](results/mix_day_100_batch.jpg)
- `mix_day_100_flip` bật lật ngang với xác suất 0,5 để xem việc đổi phía của vật thể có giúp mô hình nhận diện trên ảnh thật. AP50 thật giảm 2,9 điểm xuống 47,2, chủ yếu ở lớp `person`. Trong batch, `r046.jpg` được lật và các box xe đổi phía cùng ảnh. Người và xe trong `train-s-03-0015.jpg` vẫn nằm trong box sau khi lật. Lượt tiếp theo giữ lật ngang để đo phần thay đổi khi thêm mosaic. [Batch lật ngang](results/mix_day_100_flip_batch.jpg)
- `mix_day_100_flip_mosaic` thêm mosaic với xác suất 0,5 để kiểm tra ảnh hưởng của việc ghép cảnh và thay đổi kích thước tương đối. Mosaic được tắt ở 5 epoch cuối. Ô trên cùng bên trái của batch cho thấy box người vẫn bao phần nhìn thấy của người cạnh xe buýt. Một mảnh cảnh ở mép trên cũng cho thấy mosaic có thể cắt vật thể. AP50 thật tăng 10,7 điểm so với lượt chỉ lật, lên 57,9. Giữ cấu hình này để đánh giá tiếp trên dữ liệu độc lập khi có. [Batch mosaic](results/mix_day_100_flip_mosaic_batch.jpg)

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.8 | 64.5 | 27.0 | 56.5 | 66.7 | 74.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.5 | 49.5 | 19.5 | 31.3 | 87.2 | 99.8 |
| mix_day_100_flip_mosaic | 30+100+0 | 400 | 480 | 10 | 57.9 | 71.4 | 44.4 | 58.0 | 73.8 | 99.6 |
| mix_day_200 | 30+200+0 | 400 | 480 | 10 | 51.2 | 70.4 | 32.0 | 55.0 | 75.0 | 99.5 |
| mix_day_100 | 30+100+0 | 400 | 480 | 10 | 50.1 | 64.3 | 35.9 | 51.9 | 69.4 | 98.0 |
| mix_day_100_flip | 30+100+0 | 400 | 480 | 10 | 47.2 | 66.1 | 28.4 | 54.2 | 74.0 | 99.2 |

Chọn `mix_day_100_flip_mosaic` vì đạt AP50 cao nhất trên 24 ảnh thật. So với `real_only`, AP50 chung tăng từ 45,8 lên 57,9, thêm 12,1 điểm. AP50 của `car` tăng 6,9 điểm và của `person` tăng 17,4 điểm. Cùng 24 ảnh được dùng để so nhiều cấu hình rồi chọn lượt tốt nhất, nên mức cải thiện này có thể cao hơn kết quả trên ảnh mới. Sáu lượt chạy cùng seed 0, vì vậy chưa đo được độ dao động giữa các seed. Cần đánh giá cấu hình đã chọn trên tập ảnh độc lập để đo khả năng tổng quát hóa.
