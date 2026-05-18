import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from ingredients_map import ingredient_mapping
from difflib import get_close_matches

# Load dataset
df = pd.read_csv("dataset/recipes.csv")

# Convert ingredients column to list
df["ingredients"] = df["ingredients"].apply(lambda x: [i.strip().lower() for i in x.split(",")])

# Extract unique ingredients
all_ingredients = set()

for ingredients in df["ingredients"]:
    all_ingredients.update(ingredients)

ingredient_list = sorted(list(all_ingredients))

# Create ingredient dictionary
ingredient_to_index = {ingredient: idx for idx, ingredient in enumerate(ingredient_list)}

print("Tarif Sayısı:", len(df))
print("Malzeme sayısı:", len(ingredient_list))
#print(df.head()) projenin test aşamasında çok fazla ter kapladığı için kapattım 

# Create recipe vectors
recipe_vectors = []

for ingredients in df["ingredients"]:
    vector = [0] * len(ingredient_list)

    for ingredient in ingredients:
        index = ingredient_to_index[ingredient]
        vector[index] = 1

    recipe_vectors.append(vector)

#print("Example recipe vector:")
#print(recipe_vectors[0])


def correct_ingredient(word, valid_words):
    matches = get_close_matches(word, valid_words, n=1, cutoff=0.6)
    return matches[0] if matches else word

# ------------------------
# ÖNERİ SİSTEMİ KODU
# ------------------------

# 1. Kullanıcıdan terminal üzerinden dinamik veri alma
user_input = input("Lütfen elinizdeki malzemeleri aralarına virgül koyarak yazın (Örn: domates, soğan, tuz): ")

# Girdiyi dataset temizleme mantığınla aynı şekilde temizliyoruz
# Girdiyi temizle
user_ingredients = [i.strip().lower() for i in user_input.split(",")]

# 🔥 YAZIM HATASI DÜZELTME
corrected_ingredients = []

for item in user_ingredients:
    corrected = correct_ingredient(item, ingredient_mapping.keys())
    corrected_ingredients.append(corrected)

print("Düzeltilmiş:", corrected_ingredients)

# 🔥 MAPPING EKLE
mapped_ingredients = [ingredient_mapping.get(i, i) for i in corrected_ingredients]

print("Dönüştürülmüş malzemeler:", mapped_ingredients)

# 2. Kullanıcı vektörünü oluşturma
user_vector = [0] * len(ingredient_list)

for ingredient in mapped_ingredients:
    if ingredient in ingredient_to_index:
        index = ingredient_to_index[ingredient]
        user_vector[index] = 1

# 3. Benzerlik Hesaplaması (Cosine Similarity)
recipe_vectors_np = np.array(recipe_vectors)
user_vector_np = np.array(user_vector).reshape(1, -1)

similarities = cosine_similarity(user_vector_np, recipe_vectors_np)[0]

# 4. En çok uyuşan ilk 5 tarifin indeksini bulma
# 🔥 TÜM TARİFLER İÇİN SKOR HESAPLA
scores = []

for idx in range(len(df)):
    similarity_score = similarities[idx]
    
    recipe_time = df.iloc[idx]["time"]
    recipe_difficulty = df.iloc[idx]["difficulty"]
    
    time_score = 1 / (1 + recipe_time)
    difficulty_score = 1 / (1 + recipe_difficulty)
    
    final_score = (0.6 * similarity_score) + (0.2 * time_score) + (0.2 * difficulty_score)
    
    scores.append((idx, final_score))

# 🔥 EN İYİ 5 TARİF
scores = sorted(scores, key=lambda x: x[1], reverse=True)
top_5_indices = [i[0] for i in scores[:5]]

# 5. Sonuçları Ekrana Yazdırma
print("\n" + "="*60)
print(f"GİRDİĞİNİZ MALZEMELER: {', '.join(mapped_ingredients)}")
print("="*60)

# Ekrana basılan geçerli tarif sayısını tutmak için bir sayaç
gecerli_tarif_sayisi = 0

for idx in top_5_indices:
    similarity_score = similarities[idx]
    
    # 🔥 EKSTRA SKORLAR
    time_score = 1 / (1 + recipe_time)
    difficulty_score = 1 / (1 + recipe_difficulty)
    # 🔥 FINAL SCORE
    final_score = (0.6 * similarity_score) + (0.2 * time_score) + (0.2 * difficulty_score)
    

    # Sadece 0'dan büyük bir uyuşma varsa tarifi göster
    if similarity_score > 0.0:
        gecerli_tarif_sayisi += 1
        
        # Sütun isimlerini tam olarak veri setine göre çekiyoruz
        recipe_name = df.iloc[idx]["name"]
        recipe_time = df.iloc[idx]["time"]
        recipe_type = df.iloc[idx]["type"]
        recipe_difficulty = df.iloc[idx]["difficulty"]
        recipe_ingredients = df.iloc[idx]["ingredients"]
        # 🔥 EKSİK MALZEMELERİ BUL
        missing_ingredients = set(recipe_ingredients) - set(mapped_ingredients)
        
        # Çıktıyı formatlıyoruz
        print(f"{gecerli_tarif_sayisi}. {recipe_name} (Skor: %{final_score * 100:.1f})")
        print(f"   ⏱️ Süre: {recipe_time} | 🍽️ Tür: {recipe_type} | ⭐ Zorluk: {recipe_difficulty}")
        print(f"   📝 Malzemeler: {', '.join(recipe_ingredients)}\n")
        if missing_ingredients:
         print(f"   ❗ Eksik: {', '.join(missing_ingredients)}\n")

# Eğer döngü bittiğinde sayaç hala 0 ise, hiçbir uyuşma bulunamamış demektir
if gecerli_tarif_sayisi == 0:
    print("\nMaalesef girdiğiniz malzemelerle eşleşen bir tarif sistemimizde bulunmuyor.")
    print("Lütfen farklı malzemeler girerek tekrar deneyin.\n")