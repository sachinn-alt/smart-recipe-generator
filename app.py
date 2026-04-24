import streamlit as st
import pandas as pd
import ast
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Smart Recipe Generator",
    page_icon="🍳",
    layout="wide"
)


@st.cache_data
def load_data():
    df = pd.read_csv("clean_recipes.csv")

    # Convert string lists to Python lists
    df["ingredients"] = df["ingredients"].apply(ast.literal_eval)
    df["steps"] = df["steps"].apply(ast.literal_eval)
    df["tags"] = df["tags"].apply(ast.literal_eval)

    # Text columns
    df["ingredients_text"] = df["ingredients"].apply(lambda x: " ".join(x).lower())
    df["tags_text"] = df["tags"].apply(lambda x: " ".join(x).lower())

    return df

df = load_data()

@st.cache_resource
def build_model(data):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=4000
    )

    tfidf_matrix = vectorizer.fit_transform(data["ingredients_text"])

    return vectorizer, tfidf_matrix

vectorizer, tfidf_matrix = build_model(df)


def ingredient_score(user_ingredients, recipe_ingredients):
    user_set = set([x.lower() for x in user_ingredients])
    recipe_set = set([x.lower() for x in recipe_ingredients])

    common = user_set.intersection(recipe_set)

    if len(user_set) == 0:
        return 0

    return len(common) / len(user_set)


def apply_filters(data, cuisine=None, diet=None):

    filtered = data.copy()

    if cuisine and cuisine != "Any":
        filtered = filtered[
            filtered["tags_text"].str.contains(
                cuisine.lower(),
                na=False
            )
        ]

    if diet and diet != "Any":
        filtered = filtered[
            filtered["tags_text"].str.contains(
                diet.lower(),
                na=False
            )
        ]

    return filtered


def recommend_recipe(user_ingredients, cuisine="Any", diet="Any", top_n=3):

    filtered = apply_filters(df, cuisine, diet).reset_index()

    if len(filtered) == 0:
        return []

    idx = filtered["index"].tolist()

    query = " ".join(user_ingredients)
    query_vec = vectorizer.transform([query])

    sub_matrix = tfidf_matrix[idx]

    sim_scores = cosine_similarity(query_vec, sub_matrix).flatten()

    final_scores = []

    for i, row_id in enumerate(idx):

        row = df.loc[row_id]

        ing_score = ingredient_score(
            user_ingredients,
            row["ingredients"]
        )

        final_score = (0.6 * ing_score) + (0.4 * sim_scores[i])

        final_scores.append((row_id, final_score))

    final_scores = sorted(
        final_scores,
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    return final_scores


def generate_custom_recipe(user_ingredients, cuisine="Any", diet="Any"):

    words = [x.title() for x in user_ingredients[:2]]

    if "rice" in user_ingredients:
        suffix = "Rice Bowl"
    elif "bread" in user_ingredients:
        suffix = "Toast Delight"
    elif "pasta" in user_ingredients:
        suffix = "Pasta Special"
    elif "chicken" in user_ingredients:
        suffix = "Chicken Skillet"
    else:
        suffix = "Delight"

    recipe_name = " ".join(words) + " " + suffix

    if "chicken" in user_ingredients or "fish" in user_ingredients:
        cooking_time = "35 Minutes"
    elif "egg" in user_ingredients:
        cooking_time = "15 Minutes"
    else:
        cooking_time = "25 Minutes"

    ingredients_text = ", ".join(user_ingredients)

    method = (
        f"Heat oil in a pan and saute {user_ingredients[0]}. "
        f"Add remaining ingredients ({ingredients_text}) and season well. "
        f"Cook for a few minutes and serve hot."
    )

    return recipe_name, cooking_time, ingredients_text, method


st.title("🍳 Smart Recipe Generator")
st.write("Enter ingredients and get smart recipe recommendations.")

ingredients = st.text_input(
    "Enter Ingredients (comma separated)",
    placeholder="tomato, onion, rice"
)

col1, col2 = st.columns(2)

with col1:
    cuisine = st.selectbox(
        "Select Cuisine",
        ["Any", "Indian", "Italian", "Chinese", "Mexican"]
    )

with col2:
    diet = st.selectbox(
        "Select Diet",
        ["Any", "Vegetarian", "Vegan", "Low Fat", "Healthy"]
    )

if st.button("Generate Recipe"):

    user_ingredients = [
        x.strip().lower()
        for x in ingredients.split(",")
        if x.strip()
    ]

    if len(user_ingredients) == 0:
        st.warning("Please enter ingredients.")
        st.stop()


    st.subheader("🔍 Recommended Recipes")

    results = recommend_recipe(
        user_ingredients,
        cuisine,
        diet,
        top_n=3
    )

    if len(results) == 0:
        st.error("No matching recipes found.")

    else:
        for rank, (rid, score) in enumerate(results, 1):

            row = df.loc[rid]

            with st.container():
                st.success(
                    f"🍽 Recipe {rank}: {row['name'].title()} | Score: {round(score,3)}"
                )

                st.write(
                    f"**Ingredients:** {', '.join(row['ingredients'][:8])}"
                )

                st.write("**Steps:**")

                for step in row["steps"][:4]:
                    st.write(f"- {step}")

                st.divider()


    st.subheader("🤖 AI Custom Recipe")

    recipe_name, time_needed, ing_text, method = generate_custom_recipe(
        user_ingredients,
        cuisine,
        diet
    )

    st.info(f"**Recipe Name:** {recipe_name}")
    st.write(f"**Cooking Time:** {time_needed}")
    st.write(f"**Ingredients:** {ing_text}")
    st.write(f"**Method:** {method}")