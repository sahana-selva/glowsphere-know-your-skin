# import torch
# import streamlit as st
# import torchvision.transforms as transforms
# from PIL import Image

# # Load the trained model correctly
# @st.cache_resource
# def load_model():
#     model = torch.load("best_model.pth", map_location=torch.device("cpu"), weights_only=False)
#     model.eval()
#     return model

# model = load_model()

# # Define preprocessing function
# transform = transforms.Compose([
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
# ])

# # Streamlit UI
# st.title("Image Classification App")

# uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

# if uploaded_file:
#     image = Image.open(uploaded_file).convert("RGB")
#     st.image(image, caption="Uploaded Image", use_container_width=True)

#     # Preprocess image
#     input_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
#     # Predict
#     with torch.no_grad():
#         output = model(input_tensor)
#         predicted_class = output.argmax(1).item()

#     st.write(f"Predicted Class: {predicted_class}")
import torch
import streamlit as st
import torchvision.transforms as transforms
from PIL import Image

# Mapping label indices to skin types
label_index = {0: "Dry", 1: "Normal", 2: "Oily"}

# Skin type descriptions
skin_info = {
    "Dry": [
        "**Characteristics:** Feels tight, rough, or flaky. Can appear dull.",
        "**Causes:** Low humidity, harsh soaps, hot showers, dehydration.",
        "**Care Tips:** Use a gentle hydrating cleanser, apply moisturizer with hyaluronic acid, avoid alcohol-based skincare, and use a humidifier."
    ],
    "Normal": [
        "**Characteristics:** Balanced hydration, smooth texture, few blemishes.",
        "**Causes:** Well-maintained oil production and hydration.",
        "**Care Tips:** Maintain a healthy skincare routine with mild cleansers, lightweight moisturizers, and sunscreen."
    ],
    "Oily": [
        "**Characteristics:** Greasy appearance, enlarged pores, prone to acne.",
        "**Causes:** Overactive sebaceous glands, genetics, hormonal changes.",
        "**Care Tips:** Use oil-free cleansers, apply non-comedogenic moisturizers, and use clay masks for oil control."
    ]
}

# Load the trained model correctly
@st.cache_resource
def load_model():
    model = torch.load("best_model.pth", map_location=torch.device("cpu"), weights_only=False)
    model.eval()
    return model

model = load_model()

# Define preprocessing function
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Streamlit UI
st.title("🖼️ Skin Type Classification App")
st.write("Upload an image, and the model will predict your skin type.")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    input_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    
    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        predicted_class = output.argmax(1).item()

    predicted_label = label_index[predicted_class]

    # Display results
    st.subheader(f"**Predicted Class: {predicted_label} Skin**")

    for info in skin_info[predicted_label]:
        st.markdown(info)
