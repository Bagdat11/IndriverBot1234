import torch
from torchvision import models, transforms
from PIL import Image
import telebot
import io

# --- Пайдаланушы баптаулары ---
TOKEN = "8497946226:AAGBlUu42nnQJbU-TQbNen8nciqIezcpRdY"  # 👉 BotFather-тен алған токеніңді қой
MODEL_PATH = "best_model_multilabel.pth"  # Оқытып дайындалған модель

# --- Құрылғыны орнату ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Модельді жүктеу ---
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 4)  # 4 класс: clean, dirty, damaged, intact
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

# --- Суретті алдын ала өңдеу ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# --- Класстар ---
classes = ['clean', 'dirty', 'damaged', 'intact']

# --- Telegram бот ---
bot = telebot.TeleBot(TOKEN)


@bot.message_handler(commands=['start'])
def start_message(message):
    bot.reply_to(message, "Сәлем! 🚗 Маған автомобильдің суретін жібер, мен жағдайын анықтаймын.")


@bot.message_handler(content_types=['photo'])
def handle_photo(message):
    bot.reply_to(message, "📷 Фотоны алдым, өңдеп жатырмын...")

    # Суретті жүктеу
    file_info = bot.get_file(message.photo[-1].file_id)
    downloaded_file = bot.download_file(file_info.file_path)
    image = Image.open(io.BytesIO(downloaded_file)).convert('RGB')

    # Алдын ала өңдеу
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Болжам жасау
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.sigmoid(outputs)[0]  # multilabel
        # 0,1: clean/dirty; 2,3: damaged/intact
        clean_prob = probs[0].item()
        dirty_prob = probs[1].item()
        damaged_prob = probs[2].item()
        intact_prob = probs[3].item()

    # Ең үлкен мәнді таңдау
    cleanliness = "Таза" if clean_prob > dirty_prob else "Лас"
    integrity = "Бүтін" if intact_prob > damaged_prob else "Соғылған"

    # Кеңес қосу
    advice = ""
    if cleanliness == "Лас":
        advice += "💧 Кеңес: Машинаны жуыңыз. "
    if integrity == "Соғылған":
        advice += "🔧 Кеңес: Зақымдалған бөліктерін тексеріңіз."

    response = f"Автокөліктің жағдайы:\nТазалығы: {cleanliness}\nБүтіндігі: {integrity}\n{advice}"

    bot.reply_to(message, response)


@bot.message_handler(content_types=['text'])
def handle_text(message):
    bot.reply_to(message, f"Сен жаздың: {message.text}")


print("✅ Bot is running...")
bot.infinity_polling(timeout=60, long_polling_timeout=60)