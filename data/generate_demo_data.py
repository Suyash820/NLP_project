"""
data/generate_demo_data.py
--------------------------
Generates a synthetic demo training dataset (demo_train.csv) for the
Toxic Comment Detector when the real Jigsaw dataset is unavailable.

Usage:
    python data/generate_demo_data.py
"""

import os
import pandas as pd
import random

random.seed(42)

# ---------------------------------------------------------------------------
# Sample comment pools
# ---------------------------------------------------------------------------

NON_TOXIC_COMMENTS = [
    "I love this movie, it was fantastic!",
    "The weather today is beautiful.",
    "Great job on the presentation, very informative.",
    "I really enjoyed reading your article.",
    "Thank you for helping me with my homework.",
    "This is an amazing community, thank you everyone.",
    "I appreciate your thoughtful response.",
    "Can you recommend a good book to read?",
    "The new park in our neighborhood looks wonderful.",
    "Happy birthday! Hope you have a great day.",
    "I learned so much from this tutorial.",
    "The conference was very well organized.",
    "Your photography skills are impressive.",
    "This recipe turned out delicious, thanks!",
    "I think this project has a lot of potential.",
    "Looking forward to the team meeting tomorrow.",
    "Really appreciate the kind words everyone.",
    "The sunset was absolutely breathtaking today.",
    "Congratulations on your graduation!",
    "The customer service was excellent and responsive.",
    "I found this documentary very educational.",
    "This software update improved performance significantly.",
    "Great collaboration from all team members.",
    "The garden looks lovely this time of year.",
    "Your explanation was very clear and helpful.",
    "I enjoy visiting this website for news.",
    "The concert was an amazing experience.",
    "Everyone worked hard and it shows.",
    "I had a wonderful time at the event.",
    "Your feedback has been very constructive.",
]

TOXIC_COMMENTS = [
    "You are such an idiot, get out of here.",
    "I hate you so much, you worthless loser.",
    "Shut up you stupid moron.",
    "You are the dumbest person I have ever seen.",
    "Go die in a hole you filthy rat.",
    "You are trash and everyone knows it.",
    "Nobody likes you, you disgusting freak.",
    "You are pathetic and a complete failure.",
    "Kill yourself you worthless piece of garbage.",
    "You are ugly inside and out, you creep.",
    "You are a total scumbag and deserve nothing.",
    "What a stupid idea from a stupid person.",
    "You make me sick you horrible excuse for a human.",
    "You are a vile and disgusting creature.",
    "I wish you would just disappear forever.",
    "You are nothing but a gross little worm.",
    "Everyone hates you and you know it.",
    "You are as rotten as they come, jerk.",
    "Go away you nasty piece of work.",
    "You are the worst kind of person, pig.",
]

SEVERE_TOXIC_COMMENTS = [
    "I will find you and make you pay, you worthless idiot.",
    "Kill yourself before I do it for you, moron.",
    "You are dead to me and soon to the world.",
    "I hope you get what you deserve, trash.",
    "Your kind should be exterminated, you disgusting rat.",
]

OBSCENE_COMMENTS = [
    "That was the most disgusting filth I have ever seen.",
    "You are an obscene excuse for a human being.",
    "The content of this post is vile and obscene garbage.",
    "This kind of trash has no place in a civil discussion.",
    "You are nothing but filth and scum.",
]

THREAT_COMMENTS = [
    "I know where you live and I will make you pay.",
    "Watch your back, I am coming for you.",
    "You better run before I find you.",
    "You will regret saying that, I promise you.",
    "Consider this a warning, next time will be worse.",
]

INSULT_COMMENTS = [
    "You are the most stupid person I have ever had to deal with.",
    "What kind of moron comes up with ideas like these?",
    "Only an idiot would think that way.",
    "You must be the dumbest person alive.",
    "What a loser, can you do anything right?",
]

IDENTITY_HATE_COMMENTS = [
    "People like you should not be allowed in this country.",
    "Your kind is ruining everything for the rest of us.",
    "Go back to where you came from, you do not belong here.",
    "You people are all the same, disgusting.",
    "I cannot stand people of your type, stay away from me.",
]

# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------

def generate_dataset(output_path: str = None) -> pd.DataFrame:
    """
    Generate a balanced synthetic training CSV with multi-label annotations.

    Returns:
        DataFrame with columns:
        comment_text, toxic, severe_toxic, obscene, threat, insult, identity_hate
    """
    rows = []

    # Non-toxic examples
    for comment in NON_TOXIC_COMMENTS * 4:
        rows.append({
            "comment_text": comment,
            "toxic": 0, "severe_toxic": 0, "obscene": 0,
            "threat": 0, "insult": 0, "identity_hate": 0,
        })

    # Toxic (general)
    for comment in TOXIC_COMMENTS * 3:
        rows.append({
            "comment_text": comment,
            "toxic": 1, "severe_toxic": 0, "obscene": 0,
            "threat": 0, "insult": 1, "identity_hate": 0,
        })

    # Severe toxic
    for comment in SEVERE_TOXIC_COMMENTS * 4:
        rows.append({
            "comment_text": comment,
            "toxic": 1, "severe_toxic": 1, "obscene": 1,
            "threat": 1, "insult": 1, "identity_hate": 0,
        })

    # Obscene
    for comment in OBSCENE_COMMENTS * 4:
        rows.append({
            "comment_text": comment,
            "toxic": 1, "severe_toxic": 0, "obscene": 1,
            "threat": 0, "insult": 0, "identity_hate": 0,
        })

    # Threat
    for comment in THREAT_COMMENTS * 4:
        rows.append({
            "comment_text": comment,
            "toxic": 1, "severe_toxic": 1, "obscene": 0,
            "threat": 1, "insult": 0, "identity_hate": 0,
        })

    # Insult
    for comment in INSULT_COMMENTS * 4:
        rows.append({
            "comment_text": comment,
            "toxic": 1, "severe_toxic": 0, "obscene": 0,
            "threat": 0, "insult": 1, "identity_hate": 0,
        })

    # Identity hate
    for comment in IDENTITY_HATE_COMMENTS * 4:
        rows.append({
            "comment_text": comment,
            "toxic": 1, "severe_toxic": 0, "obscene": 0,
            "threat": 0, "insult": 0, "identity_hate": 1,
        })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"[INFO] Saved {len(df)} rows to '{output_path}'")

    return df


if __name__ == "__main__":
    # Resolve output path relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, "demo_train.csv")
    generate_dataset(output_path=out_path)
    print("[INFO] Demo dataset generation complete.")
