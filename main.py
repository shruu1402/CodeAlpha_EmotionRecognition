import os
import numpy as np
import librosa

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


# emotion labels
emotions = {
    "03": "happy",
    "04": "sad",
    "05": "angry"
}

x = []
y = []


# feature extraction
def extract_feature(file_path):

    try:

        audio, sample_rate = librosa.load(file_path, sr=None)

        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=40
        )

        return np.mean(mfccs.T, axis=0)

    except:
        return None


# dataset path
dataset_folder = "dataset"


# reading dataset
for root, dirs, files in os.walk(dataset_folder):

    for file in files:

        if file.endswith(".wav"):

            parts = file.split("-")

            if len(parts) > 2:

                emotion = parts[2]

                if emotion in emotions:

                    file_path = os.path.join(root, file)

                    feature = extract_feature(file_path)

                    if feature is not None:

                        x.append(feature)

                        y.append(emotions[emotion])


print("Files Loaded:", len(x))


# stop if no files loaded
if len(x) == 0:

    print("Dataset not found properly")

else:

    x = np.array(x)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42
    )

    model = MLPClassifier(max_iter=500)

    model.fit(x_train, y_train)

    accuracy = model.score(x_test, y_test)

    print("Accuracy:", accuracy)

    print("Project Working Successfully")