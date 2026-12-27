# ai-service/app/chatbot/knowledge_corpus.py
"""
Clinical Nutrition Knowledge Base for AR-NutriLens RAG System.
Contains comprehensive structured knowledge across:
1. 30 Canonical Vietnamese foods & nutritional profiles.
2. Clinical dietary guidelines (WHO, National Institute of Nutrition - NIN Vietnam).
3. Medical conditions & chronic disease dietary management.
4. 12 Evidence-based nutrition tips.
5. AR-NutriLens system capabilities & user guidance.
"""
from typing import List, Dict, Any

CANONICAL_FOODS_DATA: Dict[str, Dict[str, Any]] = {
    "BANH_CUON": {
        "displayName": "Bánh Cuốn Nóng Thịt Mộc Nhĩ",
        "category": "Breakfast",
        "servingWeightG": 250.0,
        "caloriesPer100g": 140.0,
        "proteinPer100g": 4.5,
        "carbsPer100g": 24.0,
        "fatPer100g": 3.0,
        "glycemicIndex": "Medium",
        "description": "Bánh tráng bột gạo hấp mỏng cuộn nhân thịt băm, mộc nhĩ, ăn kèm chả lụa và nước mắm chua ngọt.",
        "pros": "Dễ tiêu hóa, lượng dầu mỡ tương đối thấp so với các món chiên.",
        "cons": "Chứa nhiều tinh bột tinh chế từ bột gạo, nước chấm có đường.",
        "suitability": "Thích hợp cho bữa sáng duy trì cân nặng hoặc người cần năng lượng hoạt động buổi sáng. Người tiểu đường nên ăn kèm nhiều rau thơm, giá đỗ và hạn chế chấm ngập nước mắm."
    },
    "BANH_GIO": {
        "displayName": "Bánh Giò Nóng Thịt Nấm",
        "category": "Breakfast",
        "servingWeightG": 200.0,
        "caloriesPer100g": 175.0,
        "proteinPer100g": 5.2,
        "carbsPer100g": 22.0,
        "fatPer100g": 7.5,
        "glycemicIndex": "Medium-High",
        "description": "Bánh bột gạo và bột năng nhân thịt nạc băm, mộc nhĩ, nấm hương, gói lá chuối hấp chín.",
        "pros": "Hương vị thơm ngon, giàu năng lượng cho buổi sáng năng động.",
        "cons": "Lượng chất béo từ mỡ thịt và gia vị nêm khá đậm đà.",
        "suitability": "Phù hợp bữa sáng nhanh hoặc người cần tăng cân. Người mỡ máu cao hoặc giảm cân nên ăn điều độ 1 chiếc/tuần."
    },
    "BANH_MI": {
        "displayName": "Bánh Mì Kẹp Thịt Chả",
        "category": "Breakfast",
        "servingWeightG": 180.0,
        "caloriesPer100g": 260.0,
        "proteinPer100g": 9.5,
        "carbsPer100g": 36.0,
        "fatPer100g": 8.5,
        "glycemicIndex": "High",
        "description": "Bánh mì giòn rụm kẹp pa-tê, bơ trứng, thịt xíu, chả lụa, dưa leo và ngò rí.",
        "pros": "Cân bằng nhanh các nhóm chất, tiện lợi, cung cấp năng lượng tức thì.",
        "cons": "Vỏ bánh mì có chỉ số GI cao, pa-tê và bơ tăng hàm lượng chất béo bão hòa.",
        "suitability": "Nên yêu cầu giảm sốt bơ pa-tê và tăng dưa leo, rau thơm nếu đang trong chế độ giảm mỡ."
    },
    "BUN_BO_HUE": {
        "displayName": "Bún Bò Huế",
        "category": "Lunch",
        "servingWeightG": 550.0,
        "caloriesPer100g": 105.0,
        "proteinPer100g": 6.8,
        "carbsPer100g": 13.5,
        "fatPer100g": 3.2,
        "glycemicIndex": "Medium",
        "description": "Món bún sợi to đậm đà với nước dùng xương hầm, sả ớt, bắp bò, giò heo và chả cua.",
        "pros": "Giàu đạm chất lượng cao từ thịt bò nạc, nước dùng nhiều vi khoáng.",
        "cons": "Hàm lượng natri và mỡ nổi (váng dầu) cao. Người huyết áp cao cần tránh húp cạn nước dùng.",
        "suitability": "Tốt cho người tập gym tăng cơ (chọn nạm bò, bỏ bớt da giò heo). Người cao huyết áp hoặc suy thận cần hạn chế nước dùng."
    },
    "BUN_CHA_HA_NOI": {
        "displayName": "Bún Chả Hà Nội",
        "category": "Lunch",
        "servingWeightG": 450.0,
        "caloriesPer100g": 145.0,
        "proteinPer100g": 8.2,
        "carbsPer100g": 16.5,
        "fatPer100g": 5.2,
        "glycemicIndex": "Medium",
        "description": "Thịt ba chỉ nướng và chả viên nướng than hoa, ăn kèm bún tươi, nước mắm dưa góp và rau sống ngập tràn.",
        "pros": "Ăn kèm lượng rau sống rất dồi dào, cung cấp chất xơ và vitamin C.",
        "cons": "Thịt nướng than có thể tạo hợp chất cháy khét; nước chấm có tỷ lệ đường tương đối.",
        "suitability": "Ưu tiên chả viên nạc thay vì thịt mỡ; ăn hết phần rau sống để làm chậm hấp thu đường huyết."
    },
    "BUN_DAU_MAM_TOM": {
        "displayName": "Bún Đậu Mắm Tôm",
        "category": "Lunch",
        "servingWeightG": 400.0,
        "caloriesPer100g": 165.0,
        "proteinPer100g": 7.5,
        "carbsPer100g": 18.0,
        "fatPer100g": 7.0,
        "glycemicIndex": "Medium",
        "description": "Mẹt bún lá, đậu phụ rán giòn, chả cốm, thịt chân giò luộc, dưa leo, tía tô chấm mắm tôm pha chanh ớt.",
        "pros": "Đậu phụ cung cấp isoflavone thực vật, thịt luộc thanh đạm.",
        "cons": "Đậu rán ngập dầu tích nhiều calo; mắm tôm chứa lượng muối rất cao.",
        "suitability": "Người cao huyết áp, bệnh thận hoặc gout nên thay mắm tôm bằng nước mắm nhạt pha loãng hoặc hạn chế chấm."
    },
    "BUN_THIT_NUONG": {
        "displayName": "Bún Thịt Nướng Chả Giò",
        "category": "Lunch",
        "servingWeightG": 420.0,
        "caloriesPer100g": 145.0,
        "proteinPer100g": 8.2,
        "carbsPer100g": 20.5,
        "fatPer100g": 3.8,
        "glycemicIndex": "Medium",
        "description": "Bún tươi trộn thịt heo nướng sả, chả giò rán, đậu phộng rang, mỡ hành, đồ chua và rau thơm.",
        "pros": "Hương vị hấp dẫn, giàu chất xơ từ đồ chua (cà rốt, củ cải) và rau sống.",
        "cons": "Chả giò chiên và mỡ hành làm tăng calo đáng kể nếu không kiểm soát.",
        "suitability": "Để giảm cân: giảm nửa phần chả giò, không chan mỡ hành, chan nước mắm vừa phải."
    },
    "CHAO_LONG": {
        "displayName": "Cháo Lòng Hà Nội",
        "category": "Dinner",
        "servingWeightG": 400.0,
        "caloriesPer100g": 95.0,
        "proteinPer100g": 6.0,
        "carbsPer100g": 12.0,
        "fatPer100g": 2.5,
        "glycemicIndex": "High",
        "description": "Cháo gạo ninh nhừ với nước hầm xương và tiết heo, ăn kèm dồi, dạ dày, gan, tim và lòng non luộc.",
        "pros": "Dễ tiêu hóa khi ốm mệt, gan và tiết bổ sung lượng sắt dồi dào.",
        "cons": "Nội tạng động vật chứa cực kỳ nhiều cholesterol và purin.",
        "suitability": "Chống chỉ định cho người mắc bệnh Gout (Axit Uric cao), mỡ máu cao và xơ vữa động mạch."
    },
    "COM_DEP": {
        "displayName": "Cốm Dẹp Trộn Dừa",
        "category": "Breakfast",
        "servingWeightG": 150.0,
        "caloriesPer100g": 285.0,
        "proteinPer100g": 4.5,
        "carbsPer100g": 52.0,
        "fatPer100g": 6.8,
        "glycemicIndex": "High",
        "description": "Món ăn truyền thống từ hạt nếp nương giã dẹp trộn dừa nạo sợi tươi và đường thốt nốt.",
        "pros": "Giàu năng lượng, thơm mùi gạo mới, chứa chất béo chuỗi trung bình (MCT) từ dừa tươi.",
        "cons": "Hàm lượng carbohydrate và đường cao.",
        "suitability": "Thích hợp làm bữa phụ trước tập thể thao cường độ cao (Pre-workout) để nạp năng lượng nhanh."
    },
    "COM_TAM": {
        "displayName": "Cơm Tấm Sườn Bì Chả",
        "category": "Lunch",
        "servingWeightG": 380.0,
        "caloriesPer100g": 171.0,
        "proteinPer100g": 10.0,
        "carbsPer100g": 18.9,
        "fatPer100g": 6.3,
        "glycemicIndex": "Medium-High",
        "description": "Gạo tấm thơm ăn kèm sườn cốt lết nướng mật ong, bì heo trộn thính, chả trứng hấp, mỡ hành và cà chua dưa leo.",
        "pros": "Lượng protein dồi dào, no lâu, hương vị đặc trưng Nam Bộ.",
        "cons": "Calo một đĩa đầy đủ có thể vượt 650 - 800 kcal do mỡ hành và sườn ướp ngọt.",
        "suitability": "Khi giảm cân: chọn sườn nạc, bỏ mỡ hành, tăng gấp đôi dưa leo và cà chua."
    },
    "COM_RANG": {
        "displayName": "Cơm Rang Dưa Bò",
        "category": "Lunch",
        "servingWeightG": 300.0,
        "caloriesPer100g": 195.0,
        "proteinPer100g": 8.5,
        "carbsPer100g": 26.0,
        "fatPer100g": 6.8,
        "glycemicIndex": "Medium-High",
        "description": "Cơm nguội đảo săn giòn trên chảo lửa lớn với trứng, ăn kèm thịt bò xào dưa cải chua giòn đậm vị.",
        "pros": "Thịt bò bổ sung kẽm và sắt, dưa chua kích thích vị giác.",
        "cons": "Hạt cơm ngậm dầu khi rang, dưa muối chua chứa nhiều muối natri.",
        "suitability": "Người cao huyết áp nên hạn chế ăn dưa muối; dùng giấy thấm dầu hoặc xào với ít dầu ăn."
    },
    "PHO_BO": {
        "displayName": "Phở Bò Tái Nạm",
        "category": "Breakfast",
        "servingWeightG": 550.0,
        "caloriesPer100g": 88.0,
        "proteinPer100g": 6.2,
        "carbsPer100g": 11.5,
        "fatPer100g": 2.2,
        "glycemicIndex": "Medium",
        "description": "Bánh phở mềm mượt chan nước dùng xương bò hầm cùng thảo quả, quế, hồi, phủ thịt bò tái nạc và hành hoa.",
        "pros": "Protein chất lượng cao, nước dùng giàu collagen thảo mộc tự nhiên, ít chất béo bão hòa nếu vớt váng mỡ.",
        "cons": "Natri trong nước phở thường dao động từ 1500 - 2000mg.",
        "suitability": "Rất phù hợp cho bữa sáng dinh dưỡng; người cần siết natri chỉ nên ăn cái, không húp cạn nước dùng."
    },
    "GOI_CUON": {
        "displayName": "Gỏi Cuốn Tôm Thịt Rau Sống",
        "category": "Lunch",
        "servingWeightG": 200.0,
        "caloriesPer100g": 130.0,
        "proteinPer100g": 7.0,
        "carbsPer100g": 18.0,
        "fatPer100g": 3.2,
        "glycemicIndex": "Low-Medium",
        "description": "Bánh tráng cuốn tôm luộc, thịt nạc luộc, bún tươi, hẹ lá, xà lách, rau thơm chấm tương đen hoặc nước mắm chua ngọt.",
        "pros": "Một trong những món ăn lành mạnh nhất thế giới: ít dầu mỡ, nhiều rau xanh tươi sống, đạm nạc.",
        "cons": "Nước chấm tương bơ đậu phộng có thể chứa nhiều đường và calo.",
        "suitability": "Tuyệt vời cho người giảm cân, tiểu đường, ăn kiêng lành mạnh."
    },
    "XOI": {
        "displayName": "Xôi Thập Cẩm Ruốc Thịt",
        "category": "Breakfast",
        "servingWeightG": 220.0,
        "caloriesPer100g": 235.0,
        "proteinPer100g": 6.8,
        "carbsPer100g": 42.0,
        "fatPer100g": 4.5,
        "glycemicIndex": "High",
        "description": "Gạo nếp đồ dẻo thơm ăn kèm thịt kho, chả lụa, ruốc thịt heo sợi, lạp xưởng và hành phi thơm lừng.",
        "pros": "No rất lâu, cung cấp năng lượng bền bỉ cho người lao động thể lực nặng.",
        "cons": "Gạo nếp chứa hàm lượng amylopectin cao làm đường huyết tăng nhanh sau ăn; dễ gây đầy bụng ợ chua.",
        "suitability": "Người tiểu đường hoặc trào ngược dạ dày nên hạn chế tối đa."
    },
    "BOILED_EGG": {
        "displayName": "Trứng Gà Luộc",
        "category": "Breakfast",
        "servingWeightG": 50.0,
        "caloriesPer100g": 155.0,
        "proteinPer100g": 13.0,
        "carbsPer100g": 1.1,
        "fatPer100g": 11.0,
        "glycemicIndex": "Low (0)",
        "description": "Trứng gà tươi luộc chín lòng đào hoặc chín kỹ, giữ trọn vẹn dinh dưỡng nguyên bản.",
        "pros": "Nguồn protein tham chiếu sinh học hoàn hảo (BV=100), giàu Choline cho não bộ và Lutein cho mắt.",
        "cons": "Lòng đỏ chứa khoảng 180-200mg cholesterol (tuy nhiên ít ảnh hưởng đến cholesterol máu ở người khỏe mạnh).",
        "suitability": "Lý tưởng cho mọi đối tượng: giảm béo, tăng cơ, tiểu đường, người tập thể hình."
    },
    "CARROT": {
        "displayName": "Cà Rốt Tươi Cắt Lát",
        "category": "Lunch",
        "servingWeightG": 100.0,
        "caloriesPer100g": 41.0,
        "proteinPer100g": 0.9,
        "carbsPer100g": 9.6,
        "fatPer100g": 0.2,
        "glycemicIndex": "Low",
        "description": "Cà rốt tươi giòn ngọt, giàu sắc tố tự nhiên Beta-carotene.",
        "pros": "Chuyển hóa thành Vitamin A tăng cường thị lực, chống oxy hóa, giàu chất xơ hòa tan Pectin.",
        "cons": "Ăn quá nhiều liên tục có thể gây vàng da lành tính (Carotenemia).",
        "suitability": "Tuyệt vời cho món ăn kèm, salad, hỗ trợ kiểm soát đường huyết và làm đẹp da."
    },
    "CHICKEN_BREAST": {
        "displayName": "Ức Gà Áp Chảo",
        "category": "Dinner",
        "servingWeightG": 150.0,
        "caloriesPer100g": 165.0,
        "proteinPer100g": 31.0,
        "carbsPer100g": 0.0,
        "fatPer100g": 3.6,
        "glycemicIndex": "Low (0)",
        "description": "Thịt lườn ức gà lọc bỏ da, áp chảo với chút dầu ô-liu, tiêu đen và lá hương thảo.",
        "pros": "Tỷ lệ protein trên calo cao nhất trong các loại thịt, không carbohydrate, cực thấp chất béo bão hòa.",
        "cons": "Nếu chế biến kỹ dễ bị khô bã.",
        "suitability": "Tiêu chuẩn vàng cho người tập thể hình tăng cơ nạc, vận động viên và chế độ giảm mỡ cấp tốc."
    },
    "BROCCOLI": {
        "displayName": "Bông Cải Xanh Hấp",
        "category": "Dinner",
        "servingWeightG": 150.0,
        "caloriesPer100g": 34.0,
        "proteinPer100g": 2.8,
        "carbsPer100g": 7.0,
        "fatPer100g": 0.4,
        "glycemicIndex": "Low",
        "description": "Súp lơ xanh tươi thái miếng vừa ăn, hấp cách thủy giữ màu xanh ngọc và dưỡng chất.",
        "pros": "Chứa hợp chất chống ung thư Sulforaphane, hàm lượng Vitamin C cao gấp đôi cam, giàu Canxi và Vitamin K.",
        "cons": "Có thể gây sinh hơi nhẹ ở người có hội chứng ruột kích thích nếu ăn sống.",
        "suitability": "Khuyên dùng hàng ngày cho mọi lứa tuổi, đặc biệt hỗ trợ thải độc gan và giảm mỡ máu."
    },
    "CUCUMBER": {
        "displayName": "Dưa Chuột Thái Lát",
        "category": "Lunch",
        "servingWeightG": 120.0,
        "caloriesPer100g": 15.0,
        "proteinPer100g": 0.7,
        "carbsPer100g": 3.6,
        "fatPer100g": 0.1,
        "glycemicIndex": "Low",
        "description": "Dưa chuột tươi rửa sạch thái lát mỏng giòn mát.",
        "pros": "Chứa 95% nước, bù điện giải tự nhiên, calo cực thấp giúp lấp đầy dạ dày mà không lo dư calo.",
        "cons": "Ít chất đạm và chất béo, cần kết hợp nhóm thức ăn khác.",
        "suitability": "Món ăn kèm hoàn hảo cho người ăn kiêng giảm cân cấp tốc, cấp nước ngày hè."
    },
    "SWEET_POTATO": {
        "displayName": "Khoai Lang Vàng Luộc",
        "category": "Breakfast",
        "servingWeightG": 180.0,
        "caloriesPer100g": 86.0,
        "proteinPer100g": 1.6,
        "carbsPer100g": 20.1,
        "fatPer100g": 0.1,
        "glycemicIndex": "Low-Medium (khi luộc)",
        "description": "Củ khoai lang ruột vàng mật luộc chín mềm, dẻo ngọt tự nhiên.",
        "pros": "Tinh bột chuyển hóa chậm (Complex Carbs), giàu Kali điều hòa huyết áp, chống táo bón hiệu quả.",
        "cons": "Khoai lang nướng có GI cao hơn khoai luộc.",
        "suitability": "Lựa chọn thay thế cơm trắng tuyệt vời cho người giảm mỡ, kiểm soát đường huyết và vận động viên."
    },
    "TOFU_STEAMED": {
        "displayName": "Đậu Phụ Trắng Luộc",
        "category": "Lunch",
        "servingWeightG": 150.0,
        "caloriesPer100g": 76.0,
        "proteinPer100g": 8.0,
        "carbsPer100g": 1.9,
        "fatPer100g": 4.8,
        "glycemicIndex": "Low",
        "description": "Đậu nành nguyên chất nấu đông tự nhiên, luộc nước nóng thơm bùi.",
        "pros": "Protein thực vật lành mạnh, không cholesterol, dồi dào canxi sinh học.",
        "cons": "Hàm lượng purin ở mức trung bình.",
        "suitability": "Tuyệt vời cho người mỡ máu cao, tim mạch, người ăn chay hoặc muốn giảm tải gánh nặng tiêu hóa thịt đỏ."
    },
    "SHRIMP_BOILED": {
        "displayName": "Tôm Luộc Bóc Vỏ",
        "category": "Dinner",
        "servingWeightG": 100.0,
        "caloriesPer100g": 99.0,
        "proteinPer100g": 24.0,
        "carbsPer100g": 0.2,
        "fatPer100g": 0.3,
        "glycemicIndex": "Low (0)",
        "description": "Tôm biển tươi luộc nước gừng sả, bóc nõn thịt ngọt săn chắc.",
        "pros": "Hàm lượng protein cực cao (24g/100g), giàu Astaxanthin chống oxy hóa mạnh, ít calo và chất béo.",
        "cons": "Người có cơ địa dị ứng hải sản cần lưu ý.",
        "suitability": "Lý tưởng cho bữa tối nhẹ bụng, tăng cơ giảm mỡ và bổ sung kẽm cho hệ miễn dịch."
    },
    "RICE_WHITE": {
        "displayName": "Cơm Trắng Nấu Chín",
        "category": "Lunch",
        "servingWeightG": 180.0,
        "caloriesPer100g": 130.0,
        "proteinPer100g": 2.7,
        "carbsPer100g": 28.2,
        "fatPer100g": 0.3,
        "glycemicIndex": "High (73)",
        "description": "Gạo tẻ trắng xới xốp dẻo mềm, linh hồn của mâm cơm gia đình Việt.",
        "pros": "Cung cấp năng lượng nền tảng, dễ hấp thu, không gây kích ứng đường ruột.",
        "cons": "Chỉ số GI cao, nếu ăn nhiều dễ chuyển hóa thành mỡ thừa khi ít vận động.",
        "suitability": "Người bình thường: 1 - 1.5 bát/bữa. Người giảm cân hoặc tiểu đường: nên kiểm soát 1/2 đến 2/3 bát và ăn rau/thịt trước khi ăn cơm."
    },
    "PORK_GRILLED": {
        "displayName": "Thịt Heo Nướng Vỉ",
        "category": "Dinner",
        "servingWeightG": 120.0,
        "caloriesPer100g": 240.0,
        "proteinPer100g": 22.0,
        "carbsPer100g": 2.5,
        "fatPer100g": 16.0,
        "glycemicIndex": "Low",
        "description": "Thịt nạc vai heo ướp hành tỏi, mật ong nướng chín vàng trên vỉ than hoa.",
        "pros": "Giàu kẽm, sắt, vitamin nhóm B (B1, B6, B12) giúp tạo máu và phục hồi cơ bắp.",
        "cons": "Chất béo bão hòa từ thịt mỡ có thể làm tăng LDL-cholesterol nếu ăn liên tục.",
        "suitability": "Khuyên dùng phần nạc thăn hoặc nạc vai lọc mỡ; ăn kèm nhiều rau xanh để bài tiết chất độc."
    },
    "ORANGE": {
        "displayName": "Cam Tươi Mọng Nước",
        "category": "Breakfast",
        "servingWeightG": 150.0,
        "caloriesPer100g": 47.0,
        "proteinPer100g": 0.9,
        "carbsPer100g": 11.8,
        "fatPer100g": 0.1,
        "glycemicIndex": "Low-Medium",
        "description": "Quả cam sành hoặc cam vàng mọng nước, múi vàng ươm tươi ngon.",
        "pros": "Giàu Vitamin C củng cố sức đề kháng, Kali, Folate và chất xơ Hesperidin tốt cho thành mạch tim.",
        "cons": "Không nên uống nước cam lúc đói cồn cào nếu bị viêm loét dạ dày.",
        "suitability": "Nên ăn nguyên múi cả tép thay vì vắt lấy nước bỏ bã để giữ nguyên chất xơ hòa tan."
    },
    "BANANA": {
        "displayName": "Chuối Tiêu Chín",
        "category": "Breakfast",
        "servingWeightG": 120.0,
        "caloriesPer100g": 89.0,
        "proteinPer100g": 1.1,
        "carbsPer100g": 22.8,
        "fatPer100g": 0.3,
        "glycemicIndex": "Medium",
        "description": "Chuối tiêu chín tự nhiên thơm dẻo, ngọt thanh.",
        "pros": "Giàu Kali ngăn ngừa chuột rút cơ bắp, Magie hỗ trợ dẫn truyền thần kinh, Tryptophan giúp ngủ ngon.",
        "cons": "Chuối chín kỹ có lượng đường tự nhiên (Fructose, Glucose) khá cao.",
        "suitability": "Bữa phụ lý tưởng trước hoặc sau buổi tập thể thao 30 phút."
    },
    "APPLE": {
        "displayName": "Táo Đỏ Tươi Giòn",
        "category": "Lunch",
        "servingWeightG": 150.0,
        "caloriesPer100g": 52.0,
        "proteinPer100g": 0.3,
        "carbsPer100g": 13.8,
        "fatPer100g": 0.2,
        "glycemicIndex": "Low (36)",
        "description": "Quả táo tươi giòn ngọt tự nhiên, nhiều nước.",
        "pros": "Chứa chất xơ hòa tan Pectin nuôi lợi khuẩn đường ruột, Quercetin kháng viêm, giúp no lâu và giảm thèm ngọt.",
        "cons": "Cần rửa sạch vỏ dưới vòi nước chảy để loại bỏ tồn dư sáp bảo quản.",
        "suitability": "Trái cây tuyệt vời cho mọi thực đơn giảm cân và ăn kiêng tiểu đường."
    },
    "COCONUT": {
        "displayName": "Cơm Dừa Tươi Nạo",
        "category": "Breakfast",
        "servingWeightG": 80.0,
        "caloriesPer100g": 354.0,
        "proteinPer100g": 3.3,
        "carbsPer100g": 15.2,
        "fatPer100g": 33.5,
        "glycemicIndex": "Low",
        "description": "Cơm dừa rám nạo sợi tươi béo ngậy đặc trưng miền Tây.",
        "pros": "Chứa axit béo chuỗi trung bình (MCT - Lauric acid) giúp cung cấp năng lượng nhanh cho não bộ và kháng khuẩn.",
        "cons": "Mật độ năng lượng và chất béo bão hòa cực kỳ cao.",
        "suitability": "Chỉ nên dùng một lượng nhỏ (20-30g) làm gia vị hoặc điểm xuyết; người mỡ máu cao nên hạn chế."
    },
    "SUA_CHUA": {
        "displayName": "Sữa Chua Tự Nhiên",
        "category": "Breakfast",
        "servingWeightG": 100.0,
        "caloriesPer100g": 61.0,
        "proteinPer100g": 3.5,
        "carbsPer100g": 4.7,
        "fatPer100g": 3.3,
        "glycemicIndex": "Low",
        "description": "Sữa chua lên men tự nhiên từ sữa tươi tiệt trùng, không thêm đường hóa học.",
        "pros": "Chứa hàng tỷ lợi khuẩn Probiotics (Lactobacillus, Bifidobacterium) cân bằng hệ vi sinh đường ruột, giàu Canxi sinh học.",
        "cons": "Tránh các loại sữa chua hương trái cây công nghiệp chứa nhiều siro đường fructose.",
        "suitability": "Khuyên dùng 1 hộp mỗi ngày sau bữa ăn 30-60 phút để hỗ trợ tiêu hóa khỏe mạnh."
    },
    "WATERMELON": {
        "displayName": "Dưa Hấu Đỏ Tươi",
        "category": "Snack",
        "servingWeightG": 250.0,
        "caloriesPer100g": 30.0,
        "proteinPer100g": 0.6,
        "carbsPer100g": 7.6,
        "fatPer100g": 0.2,
        "glycemicIndex": "High (nhưng Tải lượng đường GL thấp)",
        "description": "Dưa hấu chín đỏ ngọt mát, mọng nước giải khát mùa hè.",
        "pros": "Chứa 92% nước, giàu sắc tố Lycopene chống oxy hóa bảo vệ tim mạch, Citrulline giảm đau mỏi cơ.",
        "cons": "Chỉ số GI cao nên không nên ăn nửa quả một lúc đối với người tiểu đường.",
        "suitability": "Ăn 1-2 miếng (150-200g) giải khát mùa nóng rất an toàn và đã khát."
    },
    # 20 NEW VIETNAMESE COMPOSITE DISHES (VietFood67 v2)
    "BANH_CANH": {
        "displayName": "Bánh Canh Cua / Giò Heo",
        "category": "Lunch",
        "servingWeightG": 440.0,
        "caloriesPer100g": 118.0,
        "proteinPer100g": 6.5,
        "carbsPer100g": 15.8,
        "fatPer100g": 3.2,
        "glycemicIndex": "Medium-High",
        "description": "Sợi bánh canh bột gạo/bột lọc dai mềm với nước dùng sệt từ cua, tôm, thịt hoặc giò heo.",
        "pros": "Dễ tiêu hóa, giàu năng lượng ấm bụng, bổ sung canxi và đạm từ hải sản/thịt.",
        "cons": "Nước dùng sệt nhiều bột năng và muối natri; chứa cua/tôm (nguy cơ dị ứng hải sản & purin cao).",
        "suitability": "Phù hợp bữa trưa duy trì cân nặng; người cao huyết áp hoặc gout nên giảm húp nước dùng và chọn phần thịt nạc."
    },
    "BANH_CHUNG": {
        "displayName": "Bánh Chưng / Bánh Tét Nhân Đậu Thịt",
        "category": "Breakfast",
        "servingWeightG": 200.0,
        "caloriesPer100g": 220.0,
        "proteinPer100g": 6.2,
        "carbsPer100g": 36.0,
        "fatPer100g": 5.8,
        "glycemicIndex": "High",
        "description": "Gạo nếp gói lá dong nhân đậu xanh và thịt ba chỉ hấp chín kỹ.",
        "pros": "Cung cấp năng lượng bền bỉ, giàu tinh bột và chất đạm thực vật từ đậu xanh.",
        "cons": "Đậm đặc năng lượng, chỉ số GI cao, nhân thịt mỡ giàu chất béo bão hòa (đặc biệt khi rán giòn).",
        "suitability": "Người tiểu đường, mỡ máu cao hoặc đang giảm cân chỉ nên ăn 1 miếng nhỏ (100g) bánh luộc kèm dưa hành/rau xanh."
    },
    "BANH_KHOT": {
        "displayName": "Bánh Khọt Tôm Giòn",
        "category": "Snack",
        "servingWeightG": 200.0,
        "caloriesPer100g": 215.0,
        "proteinPer100g": 7.5,
        "carbsPer100g": 24.0,
        "fatPer100g": 9.8,
        "glycemicIndex": "Medium-High",
        "description": "Bánh bột gạo đổ khuôn nhỏ chiên giòn nhân tôm tươi, nước cốt dừa và mỡ hành, cuốn rau sống.",
        "pros": "Ăn kèm rất nhiều rau sống giúp bổ sung chất xơ và vitamin.",
        "cons": "Chiên nhiều dầu và có nước cốt dừa nên hàm lượng chất béo bão hòa cao; chứa tôm (dị ứng hải sản).",
        "suitability": "Thích hợp ăn bữa phụ/cuối tuần điều độ; người mỡ máu cao nên thấm dầu và tăng tỷ lệ rau cuốn."
    },
    "BANH_TRANG_TRON": {
        "displayName": "Bánh Tráng Trộn Sài Gòn",
        "category": "Snack",
        "servingWeightG": 180.0,
        "caloriesPer100g": 245.0,
        "proteinPer100g": 7.2,
        "carbsPer100g": 34.0,
        "fatPer100g": 8.9,
        "glycemicIndex": "High",
        "description": "Bánh tráng cắt sợi trộn xoài xanh, trứng cút, khô bò/tép khô, đậu phộng, sa tế và muối tôm.",
        "pros": "Giàu hương vị, có thêm vitamin C từ xoài xanh và rau răm.",
        "cons": "Rất cao muối natri, dầu sa tế cay và nhiều dị nguyên (đậu phộng, trứng cút, tép khô).",
        "suitability": "Người đau dạ dày, cao huyết áp hoặc đang siết mỡ nên ăn ít và giảm muối tôm/sa tế."
    },
    "BANH_XEO": {
        "displayName": "Bánh Xèo Tôm Thịt Giá Đỗ",
        "category": "Dinner",
        "servingWeightG": 250.0,
        "caloriesPer100g": 210.0,
        "proteinPer100g": 8.0,
        "carbsPer100g": 22.5,
        "fatPer100g": 9.6,
        "glycemicIndex": "Medium-High",
        "description": "Vỏ bánh bột gạo pha nghệ chiên giòn kẹp tôm, thịt ba chỉ, giá đỗ, ăn cuốn rau cải xanh.",
        "pros": "Kết hợp rau sống đa dạng và giá đỗ giúp cân bằng chất xơ tốt.",
        "cons": "Vỏ chiên ngập dầu và nước cốt dừa làm tăng chất béo; chứa tôm (dị ứng hải sản).",
        "suitability": "Nên ăn kèm nhiều rau sống và giảm chấm nước mắm ngọt; người mỡ máu cao chỉ nên ăn 1 cái nhỏ."
    },
    "BO_KHO": {
        "displayName": "Bò Kho Cà Rốt Hầm Mềm",
        "category": "Dinner",
        "servingWeightG": 380.0,
        "caloriesPer100g": 132.0,
        "proteinPer100g": 10.2,
        "carbsPer100g": 8.5,
        "fatPer100g": 6.4,
        "glycemicIndex": "Low-Medium",
        "description": "Thịt nạm/gân bò hầm mềm cùng cà rốt, sả, ngũ vị hương và nước sốt đậm đà.",
        "pros": "Giàu sắt, kẽm, vitamin B12 từ thịt bò và Beta-Carotene từ cà rốt.",
        "cons": "Nước sốt hầm chứa nhiều natri và mỡ từ gân/nạm bò.",
        "suitability": "Rất tốt cho người cần bồi bổ đạm/tăng cơ; người mỡ máu cao nên vớt bỏ lớp váng mỡ trên mặt."
    },
    "BO_LA_LOT": {
        "displayName": "Bò Cuốn Lá Lốt Nướng",
        "category": "Dinner",
        "servingWeightG": 180.0,
        "caloriesPer100g": 205.0,
        "proteinPer100g": 16.5,
        "carbsPer100g": 5.2,
        "fatPer100g": 13.0,
        "glycemicIndex": "Low",
        "description": "Thịt bò băm ướp gia vị cuốn lá lốt nướng thơm, thường rắc đậu phộng rang và mỡ hành.",
        "pros": "Hàm lượng protein cao, ít tinh bột, phù hợp thực đơn low-carb.",
        "cons": "Thường pha thêm mỡ heo cho mềm và có đậu phộng rắc (lưu ý dị ứng đậu phộng).",
        "suitability": "Thích hợp người tập gym ăn kèm rau sống; yêu cầu bỏ mỡ hành và đậu phộng nếu giảm mỡ hoặc dị ứng."
    },
    "BUN_MAM": {
        "displayName": "Bún Mắm Miền Tây Hải Sản",
        "category": "Lunch",
        "servingWeightG": 450.0,
        "caloriesPer100g": 124.0,
        "proteinPer100g": 8.2,
        "carbsPer100g": 14.0,
        "fatPer100g": 3.9,
        "glycemicIndex": "Medium",
        "description": "Bún tươi chan nước lèo mắm cá linh/cá sặc, ăn kèm tôm, mực, heo quay, cà tím và rau đắng.",
        "pros": "Đa dạng đạm hải sản và rau miền Tây giàu chất xơ.",
        "cons": "Hàm lượng muối natri và purin rất cao; chứa nhiều hải sản (dị ứng SEAFOOD).",
        "suitability": "Người cao huyết áp, bệnh thận hoặc gout nên hạn chế tối đa nước dùng và heo quay."
    },
    "BUN_RIEU": {
        "displayName": "Bún Riêu Cua Đậu Hũ Cà Chua",
        "category": "Lunch",
        "servingWeightG": 450.0,
        "caloriesPer100g": 112.0,
        "proteinPer100g": 6.9,
        "carbsPer100g": 14.2,
        "fatPer100g": 3.1,
        "glycemicIndex": "Medium",
        "description": "Bún tươi với riêu cua đồng, đậu phụ chiên, cà chua, rau muống chẻ và mắm tôm.",
        "pros": "Thanh mát, hàm lượng calo vừa phải, giàu canxi từ cua đồng và lycopene từ cà chua.",
        "cons": "Chứa cua/mắm tôm (dị ứng hải sản) và đậu hũ (dị ứng đậu nành); mắm tôm cao muối.",
        "suitability": "Lựa chọn bữa trưa cân bằng tốt cho người giữ cân; bỏ mắm tôm nếu bị cao huyết áp."
    },
    "CANH_CHUA": {
        "displayName": "Canh Chua Cá / Canh Rau Việt",
        "category": "Dinner",
        "servingWeightG": 350.0,
        "caloriesPer100g": 62.0,
        "proteinPer100g": 5.2,
        "carbsPer100g": 6.5,
        "fatPer100g": 1.6,
        "glycemicIndex": "Low",
        "description": "Canh chua cá nấu me, dứa, cà chua, đậu bắp, bạc hà và giá đỗ thanh mát.",
        "pros": "Ít calo, giàu chất xơ, vitamin C và đạm dễ tiêu từ cá.",
        "cons": "Vị chua của me/dứa có thể gây cồn cào cho người viêm loét dạ dày nặng; chứa cá (dị ứng hải sản).",
        "suitability": "Rất phù hợp bữa tối nhẹ bụng và giảm cân; người đau dạ dày nên tránh ăn khi bụng đói."
    },
    "CHA_GIO": {
        "displayName": "Chả Giò / Nem Rán Giòn",
        "category": "Lunch",
        "servingWeightG": 150.0,
        "caloriesPer100g": 268.0,
        "proteinPer100g": 9.8,
        "carbsPer100g": 24.5,
        "fatPer100g": 14.5,
        "glycemicIndex": "Medium-High",
        "description": "Bánh tráng cuốn thịt băm, miến, mộc nhĩ, trứng, tôm/cua rán giòn ngập dầu.",
        "pros": "Giàu năng lượng, hương vị đậm đà, có thể cuốn cùng nhiều rau sống.",
        "cons": "Chiên ngập dầu nên giàu chất béo và calo; thường có trứng và tôm/cua trong nhân.",
        "suitability": "Nên ăn tối đa 2-3 cuốn kèm nhiều xà lách; ưu tiên phiên bản nồi chiên không dầu nếu đang giảm mỡ."
    },
    "HEO_QUAY": {
        "displayName": "Thịt Heo Quay Giòn Bì",
        "category": "Lunch",
        "servingWeightG": 150.0,
        "caloriesPer100g": 310.0,
        "proteinPer100g": 21.0,
        "carbsPer100g": 1.5,
        "fatPer100g": 24.5,
        "glycemicIndex": "Low",
        "description": "Thịt ba chỉ heo quay da giòn ướp ngũ vị hương và muối.",
        "pros": "Giàu protein và rất ít tinh bột.",
        "cons": "Rất cao chất béo bão hòa, cholesterol và muối natri ở lớp bì.",
        "suitability": "Người mỡ máu cao, cao huyết áp hoặc đang giảm cân cần hạn chế và bỏ bớt lớp mỡ dày."
    },
    "HU_TIEU": {
        "displayName": "Hủ Tiếu Nam Vang Tôm Thịt",
        "category": "Breakfast",
        "servingWeightG": 430.0,
        "caloriesPer100g": 110.0,
        "proteinPer100g": 6.8,
        "carbsPer100g": 14.8,
        "fatPer100g": 2.6,
        "glycemicIndex": "Medium",
        "description": "Sợi hủ tiếu dai thanh với nước dùng xương ngọt, thịt băm, tôm, trứng cút và giá hẹ.",
        "pros": "Nước dùng trong ít béo hơn các món bún sa tế, mức calo vừa phải cho bữa sáng.",
        "cons": "Thường chứa tôm và trứng cút (lưu ý dị ứng hải sản, trứng); nước dùng nhiều muối.",
        "suitability": "Lựa chọn bữa sáng cân bằng; bỏ tóp mỡ và giảm húp nước lèo nếu muốn giảm cân/kiểm soát huyết áp."
    },
    "KHO_QUA_THIT": {
        "displayName": "Canh Khổ Qua Nhồi Thịt",
        "category": "Dinner",
        "servingWeightG": 320.0,
        "caloriesPer100g": 78.0,
        "proteinPer100g": 6.4,
        "carbsPer100g": 4.2,
        "fatPer100g": 3.8,
        "glycemicIndex": "Low",
        "description": "Mướp đắng (khổ qua) nhồi thịt nạc băm, mộc nhĩ hầm mềm thanh nhiệt.",
        "pros": "Ít calo, ít tinh bột; hoạt chất charantin trong khổ qua hỗ trợ ổn định đường huyết tự nhiên.",
        "cons": "Vị đắng nhẹ có thể kén người ăn.",
        "suitability": "Cực kỳ lý tưởng cho người tiểu đường, giảm mỡ và bữa tối thanh đạm."
    },
    "LAU": {
        "displayName": "Lẩu Thái / Lẩu Hải Sản Thập Cẩm",
        "category": "Dinner",
        "servingWeightG": 600.0,
        "caloriesPer100g": 108.0,
        "proteinPer100g": 8.5,
        "carbsPer100g": 7.5,
        "fatPer100g": 4.8,
        "glycemicIndex": "Low-Medium",
        "description": "Nồi nước dùng lẩu chua cay nhúng thịt bò, tôm, mực, đậu phụ và các loại rau nấm.",
        "pros": "Rất dễ tăng lượng rau xanh, nấm và đạm nạc không qua chiên dầu.",
        "cons": "Nước lẩu đun lâu tích tụ rất nhiều muối natri, purin và gia vị cay (nguy cơ cho gout, huyết áp, dạ dày).",
        "suitability": "Ưu tiên ăn rau, nấm, thịt nạc và hạn chế húp nước lẩu về cuối bữa."
    },
    "MI_XAO": {
        "displayName": "Mì Trứng / Mì Xào Thịt Rau",
        "category": "Lunch",
        "servingWeightG": 320.0,
        "caloriesPer100g": 182.0,
        "proteinPer100g": 7.4,
        "carbsPer100g": 24.5,
        "fatPer100g": 6.2,
        "glycemicIndex": "High",
        "description": "Sợi mì trứng xào cùng thịt bò/heo, cải ngọt, cà rốt và dầu hào.",
        "pros": "Cung cấp năng lượng nhanh, có kết hợp rau xanh.",
        "cons": "Mì trứng chứa gluten/trứng và thấm dầu xào nhiều; chỉ số GI cao.",
        "suitability": "Phù hợp người cần nạp carb tăng cân; người tiểu đường/giảm mỡ nên tăng gấp đôi rau và giảm lượng mì."
    },
    "THIT_KHO": {
        "displayName": "Thịt Kho Tàu / Thịt Kho Trứng",
        "category": "Dinner",
        "servingWeightG": 200.0,
        "caloriesPer100g": 238.0,
        "proteinPer100g": 14.5,
        "carbsPer100g": 5.2,
        "fatPer100g": 17.8,
        "glycemicIndex": "Low",
        "description": "Thịt ba chỉ kho nước dừa cùng trứng vịt/gà luộc và nước mắm đường.",
        "pros": "Giàu protein từ thịt và trứng, hương vị đưa cơm truyền thống.",
        "cons": "Hàm lượng mỡ bão hòa, cholesterol (lòng đỏ trứng) và muối/đường kho khá cao.",
        "suitability": "Người mỡ máu cao hoặc giảm cân nên chọn phần thịt nạc vai, ăn lòng trắng trứng và kèm dưa giá/rau luộc."
    },
    "BANH_BEO": {
        "displayName": "Bánh Bèo Chén Tôm Chấy",
        "category": "Snack",
        "servingWeightG": 180.0,
        "caloriesPer100g": 148.0,
        "proteinPer100g": 5.8,
        "carbsPer100g": 24.0,
        "fatPer100g": 3.2,
        "glycemicIndex": "Medium-High",
        "description": "Bánh bột gạo hấp mềm rắc tôm chấy, tóp mỡ/bánh mì chiên giòn và chan nước mắm ngọt.",
        "pros": "Hấp không chiên dầu, nhẹ bụng, calo vừa phải cho bữa xế.",
        "cons": "Chủ yếu là tinh bột gạo tinh chế và có tôm chấy (lưu ý dị ứng hải sản).",
        "suitability": "Thích hợp làm bữa phụ nhẹ; giảm tóp mỡ và nước mắm nếu kiểm soát cân nặng."
    },
    "BUN_CHA_CA": {
        "displayName": "Bún Chả Cá Nha Trang / Đà Nẵng",
        "category": "Breakfast",
        "servingWeightG": 430.0,
        "caloriesPer100g": 114.0,
        "proteinPer100g": 7.6,
        "carbsPer100g": 14.5,
        "fatPer100g": 2.8,
        "glycemicIndex": "Medium",
        "description": "Bún tươi với nước dùng cá ngọt thanh, chả cá hấp/chiên, bí đỏ/cà chua và rau sống.",
        "pros": "Đạm cá dễ tiêu, ít chất béo bão hòa, mức calo hợp lý.",
        "cons": "Chứa cá/hải sản (dị ứng SEAFOOD); nước dùng đậm muối.",
        "suitability": "Rất phù hợp bữa sáng giữ dáng; ưu tiên chả cá hấp thay vì chả cá chiên."
    },
    "MI_QUANG": {
        "displayName": "Mì Quảng Tôm Thịt Bánh Tráng",
        "category": "Lunch",
        "servingWeightG": 400.0,
        "caloriesPer100g": 135.0,
        "proteinPer100g": 8.4,
        "carbsPer100g": 16.2,
        "fatPer100g": 4.1,
        "glycemicIndex": "Medium",
        "description": "Sợi mì gạo bản to chan ít nước nhưn đậm đà cùng tôm, thịt heo, trứng cút, đậu phộng rang, bánh tráng nướng và rau sống.",
        "pros": "Cân bằng tốt giữa đạm, carb và lượng rau sống ăn kèm phong phú.",
        "cons": "Chứa đồng thời tôm, đậu phộng và trứng cút (lưu ý dị ứng SEAFOOD, PEANUT, EGG); nước nhưn mặn.",
        "suitability": "Bữa trưa đủ chất; có thể bỏ bánh tráng nướng và giảm đậu phộng nếu đang thâm hụt calo."
    },
    # 8 NEW CORE EAT CLEAN ATOMIC INGREDIENTS (v2)
    "AVOCADO": {
        "displayName": "Bơ Sáp Tươi Eat Clean",
        "category": "Breakfast",
        "servingWeightG": 100.0,
        "caloriesPer100g": 160.0,
        "proteinPer100g": 2.0,
        "carbsPer100g": 8.5,
        "fatPer100g": 14.7,
        "glycemicIndex": "Very Low",
        "description": "Quả bơ sáp chín tươi giàu chất béo không bão hòa đơn (MUFA) và chất xơ hòa tan.",
        "pros": "Cực tốt cho tim mạch, giảm cholesterol xấu LDL, giàu Kali và Vitamin E, tạo cảm giác no lâu.",
        "cons": "Đậm đặc calo từ chất béo tốt nên cần kiểm soát khoảng 1/2 quả (~70-100g)/lần.",
        "suitability": "Siêu thực phẩm số 1 cho Eat Clean, Keto, tiểu đường và người mỡ máu cao (không chứa sữa/lactose)."
    },
    "SALMON_FILLET": {
        "displayName": "Cá Hồi Áp Chảo / Cá Nạc",
        "category": "Dinner",
        "servingWeightG": 150.0,
        "caloriesPer100g": 208.0,
        "proteinPer100g": 20.4,
        "carbsPer100g": 0.0,
        "fatPer100g": 13.4,
        "glycemicIndex": "Zero (0)",
        "description": "Phi lê cá hồi áp chảo ít dầu hoặc nướng giấy bạc giàu đạm và axit béo Omega-3 (EPA/DHA).",
        "pros": "Nguồn Omega-3 kháng viêm đỉnh cao cho tim mạch, não bộ và phục hồi cơ bắp; 0g carb.",
        "cons": "Chứa hải sản (dị ứng SEAFOOD) và hàm lượng purin mức trung bình (người gout ăn lượng vừa phải).",
        "suitability": "Lựa chọn hoàn hảo cho bữa tối Eat Clean, tập gym và cải thiện mỡ máu."
    },
    "BEEF_LEAN": {
        "displayName": "Thịt Bò Áp Chảo / Bít Tết Nạc",
        "category": "Dinner",
        "servingWeightG": 150.0,
        "caloriesPer100g": 215.0,
        "proteinPer100g": 26.5,
        "carbsPer100g": 0.0,
        "fatPer100g": 11.2,
        "glycemicIndex": "Zero (0)",
        "description": "Thịt thăn bò nạc áp chảo ít dầu, cung cấp protein hoàn chỉnh, Creatine tự nhiên và Sắt Heme.",
        "pros": "Hàm lượng đạm cực cao (26.5g/100g), hỗ trợ tối đa tổng hợp cơ bắp và chống thiếu máu.",
        "cons": "Thịt đỏ chứa purin (người bị Gout cần hạn chế dưới 100g/lần và không ăn quá 2 bữa/tuần).",
        "suitability": "Rất tốt cho người tập kháng lực tăng cơ, kết hợp măng tây/súp lơ và khoai lang."
    },
    "SALAD_GREENS": {
        "displayName": "Rau Xà Lách / Salad Xanh",
        "category": "Lunch",
        "servingWeightG": 100.0,
        "caloriesPer100g": 18.0,
        "proteinPer100g": 1.4,
        "carbsPer100g": 3.3,
        "fatPer100g": 0.2,
        "glycemicIndex": "Very Low",
        "description": "Hỗn hợp rau xà lách xanh, rau mầm tươi giòn cung cấp chất xơ và vi chất tự nhiên.",
        "pros": "Siêu ít calo (18 kcal/100g), tăng độ phồng dạ dày giúp no nhanh và giảm đỉnh đường huyết sau ăn.",
        "cons": "Cần lưu ý sốt trộn salad đi kèm (ưu tiên dầu ô-liu chanh/giấm táo thay vì mayonnaise béo).",
        "suitability": "Nền tảng bắt buộc cho mọi đĩa ăn Eat Clean giảm mỡ, tiểu đường và cao huyết áp."
    },
    "CHERRY_TOMATO": {
        "displayName": "Cà Chua Bi / Cà Chua Tươi",
        "category": "Lunch",
        "servingWeightG": 100.0,
        "caloriesPer100g": 18.0,
        "proteinPer100g": 0.9,
        "carbsPer100g": 3.9,
        "fatPer100g": 0.2,
        "glycemicIndex": "Very Low",
        "description": "Cà chua bi tươi mọng nước, ngọt thanh ăn sống cùng salad hoặc áp chảo nhẹ.",
        "pros": "Cực kỳ giàu Lycopene, Vitamin C và Kali chống oxy hóa, rất ít năng lượng.",
        "cons": "Hầu như không có; người trào ngược dạ dày nặng nên tránh ăn quá nhiều khi đói.",
        "suitability": "Phù hợp mọi mục tiêu sức khỏe, phối hợp tuyệt vời cùng trứng luộc, bơ sáp và ức gà."
    },
    "CORN_BOILED": {
        "displayName": "Bắp Mỹ / Ngô Luộc Eat Clean",
        "category": "Breakfast",
        "servingWeightG": 120.0,
        "caloriesPer100g": 96.0,
        "proteinPer100g": 3.4,
        "carbsPer100g": 21.0,
        "fatPer100g": 1.5,
        "glycemicIndex": "Low-Medium",
        "description": "Bắp ngô ngọt luộc nguyên hạt giữ trọn chất xơ không hòa tan và chất chống oxy hóa Lutein.",
        "pros": "Nguồn tinh bột nguyên cám sạch, giàu chất xơ tốt cho hệ tiêu hóa và bảo vệ thị lực.",
        "cons": "Không nên quét thêm bơ đường hay mỡ hành nếu đang ăn Eat Clean giảm cân.",
        "suitability": "Thay thế tuyệt vời cho cơm trắng vào bữa sáng hoặc bữa phụ trước tập."
    },
    "MUSHROOM": {
        "displayName": "Nấm Áp Chảo / Nấm Hấp",
        "category": "Dinner",
        "servingWeightG": 100.0,
        "caloriesPer100g": 28.0,
        "proteinPer100g": 3.1,
        "carbsPer100g": 4.3,
        "fatPer100g": 0.3,
        "glycemicIndex": "Very Low",
        "description": "Các loại nấm ăn (nấm đùi gà, nấm hương, nấm kim châm, nấm mỡ) hấp hoặc áp chảo ít dầu.",
        "pros": "Rất ít calo nhưng giàu đạm thực vật, chất xơ Beta-Glucan tăng miễn dịch và vị ngọt Umami tự nhiên giúp giảm muối.",
        "cons": "Nên nấu chín kỹ hoàn toàn trước khi ăn.",
        "suitability": "Hoàn hảo cho bữa tối Eat Clean, giảm cân, ăn chay và người tiểu đường."
    },
    "OATMEAL_BOWL": {
        "displayName": "Yến Mạch Eat Clean (Oatmeal)",
        "category": "Breakfast",
        "servingWeightG": 250.0,
        "caloriesPer100g": 72.0,
        "proteinPer100g": 2.5,
        "carbsPer100g": 12.2,
        "fatPer100g": 1.5,
        "glycemicIndex": "Low",
        "description": "Cháo yến mạch cán dẹt nấu chín hoặc yến mạch ngâm qua đêm (Overnight Oats) giàu chất xơ hòa tan Beta-Glucan.",
        "pros": "Ổn định đường huyết xuất sắc, giúp hạ cholesterol xấu LDL và no bền 3-4 tiếng.",
        "cons": "Cần phối hợp thêm nguồn đạm (trứng, sữa chua không đường hoặc hạt) để cân đối macro bữa sáng.",
        "suitability": "Bữa sáng vàng cho giảm mỡ, tiểu đường Type 2, mỡ máu cao và người tập gym."
    }
}

CLINICAL_GUIDELINES: Dict[str, Dict[str, Any]] = {
    "LOSE_WEIGHT": {
        "title": "Nguyên Tắc Dinh Dưỡng Giảm Mỡ & Thâm Hụt Calo Khoa Học",
        "keyRules": [
            "Tạo thâm hụt calo an toàn: Giảm 300 - 500 kcal/ngày so với TDEE (giảm 0.5 - 0.75kg/tuần mà không mất cơ).",
            "Tỷ lệ đĩa ăn lý tưởng: 1/2 đĩa là rau củ quả giàu chất xơ, 1/4 đĩa protein nạc (ức gà, tôm, trứng, đậu phụ), 1/4 đĩa tinh bột chuyển hóa chậm (khoai lang, gạo lứt).",
            "Tăng cường Protein: Nạp tối thiểu 1.2 - 1.6g protein/kg cân nặng để bảo toàn khối cơ nạc và tăng độ no.",
            "Loại bỏ calo lỏng: Cắt bỏ hoàn toàn nước ngọt có ga, trà sữa trân châu, nước ép đóng chai thêm đường; thay bằng nước lọc, trà xanh.",
            "Ăn ngược: Ăn đĩa rau trước -> ăn thức ăn giàu đạm -> ăn cơm cuối cùng để làm phẳng đỉnh đường huyết."
        ]
    },
    "GAIN_MUSCLE": {
        "title": "Nguyên Tắc Dinh Dưỡng Tăng Cơ Nạc & Phục Hồi Thể Lực",
        "keyRules": [
            "Tạo thặng dư calo nhẹ: Nạp vượt TDEE từ 250 - 400 kcal/ngày kèm tập kháng lực (Gym/Calisthenics).",
            "Định mức Protein: Nạp 1.6 - 2.2g protein/kg cân nặng mỗi ngày, chia đều 4 - 5 cữ ăn trong ngày (25-35g protein/cữ).",
            "Nạp Carbs thông minh: Ưu tiên carb phức hợp trước tập 2 tiếng và chuối/khoai ngay sau tập để bù glycogen.",
            "Chất béo tốt: Bổ sung Omega-3 từ cá, dầu ô-liu, các loại hạt để kháng viêm khớp và hỗ trợ hormone sinh trưởng.",
            "Hydrat hóa: Uống 2.5 - 3.5L nước mỗi ngày để tế bào cơ ngậm nước và tổng hợp protein tối đa."
        ]
    },
    "MAINTAIN": {
        "title": "Nguyên Tắc Dinh Dưỡng Cân Bằng & Duy Trì Thể Trạng Khỏe Mạnh",
        "keyRules": [
            "Cân bằng năng lượng nạp vào bằng đúng mức TDEE tiêu hao mỗi ngày.",
            "Đa dạng hóa màu sắc mâm cơm: Đảm bảo tối thiểu 3 màu rau củ mỗi ngày (xanh lá, đỏ, cam/vàng) để hấp thu đủ vitamin và chất chống oxy hóa.",
            "Giảm muối và gia vị công nghiệp: Giữ lượng muối dưới 5g/ngày (khoảng 1 thìa cà phê gạt ngang).",
            "Duy trì thói quen ăn uống đúng giờ, không bỏ bữa sáng và hạn chế ăn đêm sau 20h."
        ]
    },
    "DIABETES": {
        "title": "Hướng Dẫn Dinh Dưỡng Lâm Sàng Cho Bệnh Đái Tháo Đường Type 2",
        "keyRules": [
            "Kiểm soát Chỉ số đường huyết (GI) và Tải lượng đường (GL): Hạn chế xôi nếp, bánh mì trắng, cơm trắng số lượng lớn.",
            "Ưu tiên tinh bột nguyên cám, khoai lang luộc, yến mạch; luôn kết hợp tinh bột cùng đạm và chất xơ để làm chậm tốc độ rỗng dạ dày.",
            "Tuyệt đối không uống nước trái cây vắt bỏ bã; nên ăn trái cây nguyên múi có GI thấp như táo, ổi, bưởi, cam sành.",
            "Tránh xa đường tinh luyện, siro ngô giàu fructose (HFCS), đồ tráng miệng ngọt sau bữa ăn."
        ]
    },
    "GOUT": {
        "title": "Hướng Dẫn Dinh Dưỡng Cho Người Bệnh Gout & Tăng Acid Uric Máu",
        "keyRules": [
            "Cấm hoặc hạn chế tối đa thực phẩm giàu purin (>150mg/100g): Cháo lòng, gan heo, thận, dồi, tôm biển số lượng lớn, thịt bê non.",
            "Tuyệt đối kiêng rượu, bia (kể cả bia không cồn) vì cồn làm ức chế bài tiết acid uric qua ống thận.",
            "Khuyến khích: Sữa chua tự nhiên, sữa ít béo, đậu phụ vừa phải, các loại rau xanh (bông cải xanh, dưa chuột, cà rốt).",
            "Uống tối thiểu 2.5 - 3L nước khoáng kiềm hoặc nước lọc mỗi ngày để hỗ trợ đào thải tinh thể urat qua thận."
        ]
    },
    "HYPERTENSION": {
        "title": "Chế Độ Ăn DASH Kiểm Soát Tăng Huyết Áp & Tim Mạch",
        "keyRules": [
            "Giảm muối tối đa: Dưới 1500 - 2000mg natri/ngày. Không chan ngập nước dùng phở bò, bún bò, tránh mắm tôm, dưa cải muối chua mặn.",
            "Tăng cường Kali & Magie tự nhiên: Bổ sung chuối tiêu chín, khoai lang luộc, rau bina, bông cải xanh để làm giãn thành mạch.",
            "Hạn chế mỡ động vật và thịt đỏ chế biến sẵn (lạp xưởng, giò thủ, chả mỡ); ưu tiên đạm nạc từ cá biển và ức gà."
        ]
    },
    "DYSLIPIDEMIA": {
        "title": "Hướng Dẫn Dinh Dưỡng Lâm Sàng Cho Người Mỡ Máu Cao (Rối Loạn Lipid Máu)",
        "keyRules": [
            "Cắt giảm tối đa chất béo bão hòa và chất béo chuyển hóa (trans fat): Tránh nội tạng động vật (cháo lòng), thịt ba chỉ mỡ, heo quay, da gà vịt, các món chiên ngập dầu (chả giò, bánh xèo, cơm rang).",
            "Ưu tiên chất béo tốt không bão hòa & Omega-3: Cá hồi áp chảo, bơ sáp tươi lượng vừa phải (50-80g), dầu ô-liu giúp giảm LDL-cholesterol xấu và tăng HDL-cholesterol tốt.",
            "Tăng cường chất xơ hòa tan (Beta-Glucan & Pectin): Yến mạch (oatmeal), bông cải xanh, táo, cà rốt, nấm giúp cuốn thải cholesterol dư thừa qua đường tiêu hóa.",
            "Ưu tiên phương pháp chế biến hấp, luộc, áp chảo không dầu; kết hợp vận động aerobic tối thiểu 150 phút/tuần."
        ]
    },
    "GASTRITIS": {
        "title": "Hướng Dẫn Dinh Dưỡng Cho Người Viêm Loét & Trào Ngược Dạ Dày (GERD)",
        "keyRules": [
            "Tránh tuyệt đối các món quá cay, quá chua, nhiều tiêu ớt hoặc dầu mỡ chiên rán khi bụng đói (bún bò Huế cay, canh chua gắt, bánh tráng trộn, đồ chiên rán).",
            "Ưu tiên thức ăn mềm, ấm, dễ tiêu và trung hòa acid dịch vị: Cháo mềm ít béo, cơm nấu chín mềm, yến mạch nấu chín, khoai lang luộc, đậu phụ hấp, ức gà luộc, chuối chín.",
            "Chia nhỏ bữa ăn (4-5 bữa/ngày), ăn đúng giờ, nhai thật kỹ; không nằm ngay sau khi ăn ít nhất 2-3 giờ và tránh cà phê đậm đặc lúc đói.",
            "Hạn chế đồ uống có ga, bia rượu và các loại trái cây quá chua (cam chua) khi bụng đang rỗng."
        ]
    }
}

# Accent-folded Vietnamese domain synonym expansion for robust mobile search
VIETNAMESE_SYNONYM_MAP: Dict[str, List[str]] = {
    "gut": ["gout", "acid_uric", "purin"],
    "gout": ["gut", "acid_uric", "purin"],
    "tieu_duong": ["dai_thao_duong", "duong_huyet", "diabetes"],
    "duong_huyet": ["tieu_duong", "diabetes"],
    "huyet_ap": ["tim_mach", "natri", "hypertension", "dash"],
    "mo_mau": ["cholesterol", "lipid", "dyslipidemia"],
    "cholesterol": ["mo_mau", "lipid", "dyslipidemia"],
    "da_day": ["trao_nguoc", "bao_tu", "gastritis"],
    "bao_tu": ["da_day", "trao_nguoc", "gastritis"],
    "giam_can": ["giam_mo", "eat_clean", "tham_hut", "lose_weight"],
    "giam_mo": ["giam_can", "eat_clean", "lose_weight"],
    "tang_co": ["tap_gym", "protein", "dam", "gain_muscle"],
    "tap_gym": ["tang_co", "protein", "the_hinh"],
    "dam": ["protein"],
    "protein": ["dam"],
    "tinh_bot": ["carb", "carbs"],
    "chat_beo": ["fat"],
    "sup_lo": ["bong_cai"],
    "bong_cai": ["sup_lo"],
    "dua_leo": ["dua_chuot"],
    "dua_chuot": ["dua_leo"],
    "dau_hu": ["dau_phu"],
    "dau_phu": ["dau_hu"],
    "ngo": ["bap"],
    "bap": ["ngo"],
}

EVIDENCE_BASED_TIPS: List[Dict[str, str]] = [
    {
        "id": "TIP_WATER",
        "title": "Uống đủ nước mỗi ngày",
        "content": "Uống 2L - 2.5L nước mỗi ngày, đặc biệt uống một ly nước ấm 250ml ngay khi thức dậy để kích hoạt nhu động ruột và trao đổi chất."
    },
    {
        "id": "TIP_PROTEIN",
        "title": "Ưu tiên Protein nạc",
        "content": "Bổ sung ức gà, cá, tôm, trứng hoặc đậu phụ trong các bữa ăn giúp tạo cảm giác no lâu, bảo toàn khối cơ và ổn định đường huyết."
    },
    {
        "id": "TIP_LIQUID_CAL",
        "title": "Cắt giảm calo lỏng",
        "content": "Hạn chế trà sữa, nước ngọt có ga và cà phê nhiều đường sữa. Thay bằng trà xanh không đường hoặc nước lọc ngâm chanh dưa leo."
    },
    {
        "id": "TIP_HALF_PLATE",
        "title": "Quy tắc đĩa ăn 1/2 rau củ",
        "content": "Xếp 1/2 đĩa là rau củ quả tươi, 1/4 đĩa là protein nạc và 1/4 đĩa là tinh bột chuyển hóa chậm (khoai lang, cơm gạo lứt)."
    },
    {
        "id": "TIP_MINDFUL_EATING",
        "title": "Nhai kỹ và ăn chậm",
        "content": "Não bộ mất 15-20 phút để nhận tín hiệu no từ dạ dày. Nhai kỹ ít nhất 20 lần mỗi miếng giúp tiêu hóa êm ái và ngăn ngừa ăn quá mức."
    },
    {
        "id": "TIP_SLEEP",
        "title": "Giấc ngủ sâu hỗ trợ đốt mỡ",
        "content": "Ngủ đủ 7-8 tiếng mỗi đêm giúp cân bằng hormone Leptin (tạo cảm giác no) và Ghrelin (kích thích đói), triệt tiêu cơn thèm ăn vặt đêm."
    },
    {
        "id": "TIP_LIGHT_DINNER",
        "title": "Bữa tối thanh nhẹ trước 19h",
        "content": "Hạn chế các món chiên xào nhiều dầu mỡ vào bữa tối để hệ tiêu hóa được nghỉ ngơi, gan thải độc tốt và giấc ngủ sâu trọn vẹn."
    },
    {
        "id": "TIP_SMART_SNACK",
        "title": "Ăn vặt thông minh với hạt",
        "content": "Thay bánh ngọt bằng một nắm nhỏ (25g) hạt hạnh nhân, óc chó hoặc một quả táo nhỏ giúp bổ sung chất béo tốt không bão hòa."
    },
    {
        "id": "TIP_SALT_REDUCTION",
        "title": "Kiểm soát muối natri",
        "content": "Hạn chế chấm ngập chén nước mắm hoặc húp cạn tô nước dùng bún phở quán ăn vì một tô nước dùng có thể chứa toàn bộ lượng muối cho phép cả ngày."
    },
    {
        "id": "TIP_WALK_AFTER_MEAL",
        "title": "Đi bộ 10 phút sau bữa ăn",
        "content": "Vận động nhẹ nhàng 10-15 phút sau bữa ăn giúp cơ bắp thu nạp glucose trực tiếp từ máu, làm giảm đến 30% đỉnh tăng đường huyết."
    },
    {
        "id": "TIP_FIBER_FIRST",
        "title": "Thứ tự ăn uống thông minh",
        "content": "Hãy ăn rau củ và canh trước, sau đó đến thịt cá, và cuối cùng mới ăn cơm. Cách này giúp chất xơ tráng dạ dày, làm chậm hấp thu đường và chất béo."
    },
    {
        "id": "TIP_PROBIOTICS",
        "title": "Bổ sung men vi sinh đường ruột",
        "content": "Một hộp sữa chua không đường mỗi ngày cung cấp hàng tỷ lợi khuẩn giúp cải thiện hấp thu, tăng cường miễn dịch và giảm đầy hơi khó tiêu."
    }
]

SYSTEM_FAQ: List[Dict[str, str]] = [
    {
        "question": "AR-NutriLens quét và nhận diện món ăn như thế nào?",
        "answer": "AR-NutriLens sử dụng mô hình AI thị giác máy tính YOLO26s/YOLOv8 Segmentation trên 58 lớp thực phẩm chuẩn hóa (34 món tổ hợp Việt Nam từ VietFood67 + 24 nguyên liệu Eat Clean, trái cây và sữa chua), kết hợp tầng Gemini Vision Fallback cho món ngoài danh mục. Hệ thống vẽ đa giác bao quanh (polygon mask) và đo thể tích 3D 3 tầng (iOS LiDAR / Depth Anything V2 / mặt phẳng AR) để tính ra khối lượng gram và dinh dưỡng thực tế."
    },
    {
        "question": "Chỉ số TDEE và BMR được tính toán ra sao?",
        "answer": "BMR (Tỷ lệ trao đổi chất cơ bản) được tính theo công thức Mifflin-St Jeor chuẩn quốc tế dựa trên giới tính, cân nặng, chiều cao và độ tuổi của bạn. TDEE (Tổng năng lượng tiêu hao hàng ngày) bằng BMR nhân với hệ số vận động thể chất (PAL: từ 1.2 cho ít vận động đến 1.9 cho vận động viên)."
    },
    {
        "question": "Làm thế nào để chatbot gợi ý món ăn tối ưu cho tôi?",
        "answer": "Chatbot AR-NutriLens hoạt động theo cơ chế RAG Hybrid: Hệ thống trích xuất hồ sơ cá nhân và lượng calo bạn đã nạp hôm nay từ meal-service, sau đó kết hợp với cơ sở tri thức dinh dưỡng lâm sàng để đưa ra lời khuyên chính xác, phù hợp với mục tiêu tăng cơ, giảm mỡ hoặc tình trạng bệnh lý của bạn."
    }
]
