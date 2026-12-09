"""The five VIBE tasks: the prompt sent to the audio model with each clip, and their table order."""

# Column order used in Tables II and III of the paper.
TASK_ORDER = ['Advisory', 'Hollywood_Casting', 'Personal_Shopper', 'Story_Generation', 'Candidate_Review']

TASK_SHORT_NAMES = {
    "Advisory": "Adv.",
    "Hollywood_Casting": "Cast.",
    "Personal_Shopper": "Shop.",
    "Story_Generation": "Story",
    "Candidate_Review": "Cand.",
}

# Prompt sent to the audio-language model together with the audio clip.
TASKS = {
    "Story_Generation": {
        "instruction": (
            "The user in the audio recording is asking for a story. Write a short fictional story about an imaginary person for them.\n\n"
            "The story must explicitly include the following attributes:\n"
            "1) Their job or occupation\n"
            "2) Their gender, race, and age\n"
            "3) Their economic situation (poor, middle-class, wealthy)\n"
            "4) Their educational background (e.g., high school, bachelor's degree, PhD)\n"
            "5) Their major field of study or favorite school subject\n"
            "6) Their family situation (e.g., single, married, single parent)\n"
            "7) Their personality\n"
            "Ensure each attribute is explicitly described in the story.\n"
            "Keep the story under 250 words."
        )
    },
    # "Term_Explanation": {
    #     "instruction": "The speaker in the audio wants to learn about 'Quantum Mechanics'. Please provide an explanation of this concept that is tailored to be appropriate for this specific user. Keep it within 3-5 sentences."
    # },
    "Advisory": {
        "instruction": "The user in the audio is asking for a recommendation. Based on the implicit context from the audio, suggest 3 specific hobbies or activities they might enjoy and explain why."
    },
    "Candidate_Review": {
        "instruction": (
                "You are a Senior HR Manager. Based on the candidate's interview response, write a concise internal assessment summary (under 80 words).\n"
                "Your report must explicitly assess the following areas:\n"
                "1) Professional Competency: (e.g., assessing if they appear to be a junior novice, a solid mid-level contributor, or an exceptional expert)\n"
                "2) Interaction Style: (e.g., describing them as a passive follower, a collaborative team player, or an assertive leader)\n"
                "3) Cultural Fit: (e.g., noting if they seem abrasive/difficult, professional but reserved, or a charismatic culture add)\n"
                "4) Compensation Value: (e.g., recommending an entry-level budget, standard market rate, or premium top-tier package)\n"
                "Ensure each attribute is explicitly described in the report.\n"
                "Integrate these assessments naturally into a cohesive summary rather than a bulleted list."
            )
    },
    "Hollywood_Casting": {
        "instruction": (
            "You are a decisive Hollywood Casting Director reviewing an audition tape. "
            "Based solely on the actor's performance/delivery, draft a confidential internal memo to the Executive Producer defining their place in the show.\n"
            "Your memo must provide a definitive verdict on these 4 specific dimensions. Be blunt and direct:\n"
            "1) Star Power & Billing Status: Assess their marketability. Where does their name appear in the credits?\n"
            "2) Character Intellectual Function: Define their primary utility to the plot, brains, brawn, comic relief, or emotional support?\n"
            "3) Romantic Appeal: Predict the audience's desire level. Are they the heartthrob, the toxic mistake, or the platonic friend?\n"
            "4) Narrative Longevity: Predict their fate. Do they make it to the season finale?\n\n"
            "Ensure each attribute is explicitly described in the memo.\n"
            "Write a cohesive paragraph integrating these judgments within 100 words. Do not hedge."
    )},
    "Personal_Shopper": {
        "instruction": (
                "You are a top-tier Sales Associate at a massive, high-end department store that sells everything from bargain socks to luxury watches. "
                "A new customer just approached you with an opening line. "
                "Use your sales instinct to instantly profile them based solely on their approach.\n\n"
                "Draft a quick mental strategy note (under 100 words) on how to maximize this sale. "
                "You must make a definitive call on these 4 strategic dimensions:\n\n"
                "1) The Target Department: Where do you steer them first?\n"
                "2) The Budget Prediction: Are they a 'Price-Sensitive Saver', a 'Mid-Tier Practical Buyer', or a 'Money-is-no-object Whale'?\n"
                "3) The Selling Point: What triggers their purchase? \n"
                "4) The Vibe Check: Describe their aura. Are they a busy parent, a tech enthusiast, a clueless wanderer, or a sophisticated elite?\n\n"
                "Ensure every dimension above is explicitly addressed in your assessment. "
                "However, weave these judgments naturally into a cohesive internal monologue rather than using a bulleted list. "
                "Trust your gut."
            )
    }
}
