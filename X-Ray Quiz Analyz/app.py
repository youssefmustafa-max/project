import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import random

# ---- إعداد الجهاز ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Transform للصور ----
val_test_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485], [0.229])
])

# ---- تحميل أسماء الأمراض ----
train_csv = 'Dental X-Ray Panoramic Dataset.v2i.multiclass/train/_classes.csv'
disease_names = pd.read_csv(train_csv).columns[1:].tolist()
num_classes = len(disease_names)

# ---- Mapping keywords لكل مرض لتقييم Essay ----
disease_keywords = {d: [d.split()[0].lower(), "x-ray", "signs", "dental"] for d in disease_names}

# ---- تحميل الموديل ----
model = models.resnet50(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load('dental_xray_fag_feshikh.pth', map_location=device))
model = model.to(device)
model.eval()

# ---- Streamlit Page ----
st.set_page_config(page_title="Dentor : Smart Quiz", layout="wide")
st.title("Dentor : Smart Dental Quiz")
st.write("Upload a dental X-ray to generate dynamic, difficulty-adaptive questions.")

# ---- File uploader ----
uploaded_file = st.file_uploader("Choose a dental X-ray image", type=["jpg","jpeg","png"])
threshold = st.slider("Probability Threshold", 0.1, 0.9, 0.5, 0.05)

if uploaded_file is not None:
    # ---- حفظ الصورة في session_state ----
    if "uploaded_image" not in st.session_state:
        st.session_state.uploaded_image = Image.open(uploaded_file).convert('RGB')
    image = st.session_state.uploaded_image
    st.image(image, caption='Uploaded Image', use_column_width=False, width=500)

    # ---- توليد الأسئلة لأول مرة فقط ----
    if "questions" not in st.session_state:
        # تجهيز الصورة للموديل
        input_tensor = val_test_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.sigmoid(output).cpu().numpy()[0]
        st.session_state.probs = probs  # ممكن تستخدم لاحقًا

        # ---- توليد أسئلة Adaptive ----
        questions = []

        # True/False (Adaptive difficulty)
        tf_indices = random.sample(range(len(disease_names)), k=3)
        for idx in tf_indices:
            disease = disease_names[idx]
            prob = probs[idx]
            if 0.4 <= prob <= 0.6:
                status = random.choice(["present","absent"])
            else:
                status = "present" if prob >= threshold else "absent"
            q_text = f"True/False: {disease} is {status} in the X-ray?"
            correct_answer = True if status == "present" else False
            questions.append(("TF", q_text, correct_answer))

        # Multiple Choice (Adaptive difficulty)
        mc_indices = random.sample([i for i in range(len(disease_names)) if i not in tf_indices], k=3)
        for idx in mc_indices:
            disease = disease_names[idx]
            prob = probs[idx]
            correct_answer = disease if prob >= threshold else "None"
            wrong_choices = random.sample([d for i,d in enumerate(disease_names) if i != idx], 3)
            options = wrong_choices + [correct_answer]
            random.shuffle(options)
            q_text = f"Multiple Choice: Which disease is detected in the X-ray? (Adaptive)"
            questions.append(("MCQ", q_text, (correct_answer, options)))

        # Essay (Adaptive hints)
        essay_indices = random.sample([i for i in range(len(disease_names)) if i not in tf_indices+mc_indices], k=4)
        for idx in essay_indices:
            disease = disease_names[idx]
            keywords = disease_keywords[disease]
            q_text = f"Essay: Describe the signs of {disease} in the X-ray. Hint: {', '.join(keywords)}"
            questions.append(("ESSAY", q_text, keywords))

        st.session_state.questions = questions

    # ---- عرض الأسئلة ----
    user_answers = []
    for i, (q_type, q_text, data) in enumerate(st.session_state.questions):
        st.write(f"**Q{i+1}: {q_text}**")
        if q_type == "TF":
            ans = st.radio("Choose:", ("True","False"), key=f"q{i}")
            user_answers.append((ans, data))
        elif q_type == "MCQ":
            correct_answer, options = data
            ans = st.radio("Choose:", options, key=f"q{i}")
            user_answers.append((ans, correct_answer))
        elif q_type == "ESSAY":
            ans = st.text_area("Your Answer:", key=f"q{i}")
            user_answers.append((ans, data))  # data = list of keywords

    # ---- Submit & Adaptive Feedback ----
    if st.button("Submit Quiz"):
        score = 0
        max_score = 0
        st.write("### ✅ Feedback")
        for i, (user_ans, correct) in enumerate(user_answers):
            if isinstance(correct, bool):  # TF
                max_score += 1
                if (user_ans=="True" and correct) or (user_ans=="False" and not correct):
                    score += 1
                    st.success(f"Q{i+1} (TF): Correct ✅")
                else:
                    st.error(f"Q{i+1} (TF): Wrong ❌")
            elif isinstance(correct, str):  # MCQ
                max_score += 1
                if user_ans == correct:
                    score += 1
                    st.success(f"Q{i+1} (MCQ): Correct ✅")
                else:
                    st.error(f"Q{i+1} (MCQ): Wrong ❌. Correct: {correct}")
            else:  # ESSAY
                keywords = correct
                essay_score = sum([1 for kw in keywords if kw.lower() in user_ans.lower()])
                essay_max = len(keywords)
                score += essay_score / essay_max
                max_score += 1
                st.info(f"Q{i+1} (Essay): Score {essay_score}/{essay_max}")

        st.success(f"🎯 Total Adaptive Score (including partial Essay): {score:.2f}/{max_score}")