"""Text cleaning shared by training and the app, so the two can never drift apart."""
import re

TOKEN_PATTERN = r"(?u)\b\w[\w+#]*"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z+#]+", " ", text)  # keeps c++ and c#
    return text.strip()
