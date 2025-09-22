import re

TRAIN_DATA_PATH = "train.csv"
TASK_DATA_PATH = "task_data.txt"
MODEL_FILE = "space_restorer_model.joblib"
THRESHOLD_FILE = "best_threshold.txt"
SUBMISSION_FILE = "submission.csv"

RUS_VOWELS  = set("аеёиоуыэюяАЕЁИОУЫЭЮЯ")
RUS_LETTERS = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
LAT_LETTERS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
DIGITS      = set("0123456789")

# --- Константы для пост-обработки ---
PUNCT_NO_SPACE_BEFORE = set(",;:.?!)]»")
PUNCT_SPACE_AFTER     = set(",;:?!)»")
DASHES                = "—–-"
PUNCT = set(",.!?:;)]}»")

BRANDS = {
    "iphone","ipad","macbook","imac","airpods",
    "samsung","lg","sony","tcl","huawei","honor","oppo","xiaomi","redmi","realme",
    "bosch","indesit","atlant","dyson","jbl","tp-link","tplink","msi","asus","dell","lenovo","acer","hp",
    "gibson","fender","yamaha","merida","stels","giant","casio","lego","redmond",
    "playstation","ps","xbox","nintendo","rtx","gtx","intel","amd","nvidia",
    "philips","toshiba","sharp","tcl","olympus","canon","nikon","pixel","oneplus",
    "икеа","икея","сбербанк","яндекс","авито"
}
BRANDS_SORTED = sorted(BRANDS, key=len, reverse=True)

UNITS = r"(дюйм(?:ов|а)?|см|мм|м|кг|г|мг|л|литр(?:ов|а)?|гб|тб|gb|tb)"
RE_NUM_UNITS = re.compile(rf"(\d+){UNITS}", flags=re.IGNORECASE)
RE_LET_DIG = re.compile(r"([A-Za-zА-Яа-яЁё]+)(\d+)")
RE_DIG_LET = re.compile(r"(\d+)([A-Za-zА-Яа-яЁё]+)")
RE_GPU = re.compile(r"(rtx|gtx)(\d{3,4}[a-z]{0,3})", flags=re.IGNORECASE)
RE_IPHONE = re.compile(r"(iphone)(\d{1,2}[a-z]*)\b", flags=re.IGNORECASE)
RE_LG_NUM = re.compile(r"(lg)(\d{2,3})", flags=re.IGNORECASE)
RE_PS = re.compile(r"(ps)(\d{1,2})", flags=re.IGNORECASE)
RE_XBOX_SERIES = re.compile(r"(xbox)(series)([a-z])?", flags=re.IGNORECASE)