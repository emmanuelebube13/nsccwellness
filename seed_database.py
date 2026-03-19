import os
from dotenv import load_dotenv
from supabase import create_client, Client
from google import genai
from google.genai import types

# --- 1. CONFIGURATION ---
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY") 
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Clients
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# --- 2. THE COMBINED NSCC/NS DATA ---
nscc_resources = [
    {
        "content": "NSCC Student Crisis Line: For immediate campus support, use the NSCC Student Crisis Line, available through Student Services.",
        "metadata": {"category": "Crisis", "name": "NSCC Crisis Line"}
    },
    {
        "content": "NSCC Counselling: Book a session with an NSCC counsellor. Appointments are available in-person at your campus or virtually. This helps with academic stress, personal issues, and mental health.",
        "metadata": {"category": "Mental Health", "name": "NSCC Counselling"}
    },
    {
        "content": "Peer Support Programs: Connect with trained NSCC student peers who have been through similar experiences and can offer guidance and a listening ear.",
        "metadata": {"category": "Community", "name": "Peer Support"}
    },
    {
        "content": "Food Security Resources: If you are struggling to afford groceries, NSCC provides campus food banks, meal programs, and emergency support, no questions asked.",
        "metadata": {"category": "Basic Needs", "name": "Food Security"}
    },
    {
        "content": "Academic Accommodations: Wellness affects academic performance. NSCC offers accommodation support if you are struggling with classes due to mental or physical health.",
        "metadata": {"category": "Academic", "name": "Academic Accommodations"}
    },
    {
        "content": "Emergency and Crisis Supports: There are 24/7 supports available. Call 911 if you or someone you know is physically at risk. Call or text 988 for the National Suicide Crisis Helpline. Call the Provincial Mental Health Crisis Line at 902-429-8167 or 1-888-429-8167 (toll-free). Here 24/7 Nova Scotia is also available at 1-800-268-9700.",
        "metadata": {"category": "Emergency", "name": "24/7 Crisis Lines"}
    },
    {
        "content": "Gambling and Substance Use: For information and tools regarding substance use and problem gambling, visit the Nova Scotia Mental Health and Addictions gambling resource: https://mha.nshealth.ca/en/topics/substance-use-and-gambling/gambling and the 101 series: https://mha.nshealth.ca/en/tools/problem-gambling-mental-health-and-addiction-101-series",
        "metadata": {"category": "Addiction", "name": "Gambling & Substance Use"}
    },
    {
        "content": "SMART Recovery: A self-management and recovery training program for overcoming addiction and problematic behaviors. Learn more here: https://mha.nshealth.ca/en/tools/smart-recovery-self-management-and-recovery-training",
        "metadata": {"category": "Addiction", "name": "SMART Recovery"}
    },
    {
        "content": "Mental Health 101: For general mental health education and tools, check out the Mental Health 101 tools: https://mha.nshealth.ca/en/tools/mental-health-101",
        "metadata": {"category": "Education", "name": "Mental Health 101"}
    },
    {
        "content": "Access Wellness: To access general mental health and wellness services through Nova Scotia Health, visit: https://mha.nshealth.ca/en/services/access-wellness",
        "metadata": {"category": "Mental Health", "name": "Access Wellness"}
    },
    {
        "content": "HealthyMindsNS: Provides a suite of online mental health resources tailored for post-secondary students in Nova Scotia: https://healthymindsns.ca/",
        "metadata": {"category": "Student Resources", "name": "Healthy Minds NS"}
    },
    {
        "content": "Good2Talk Nova Scotia: Provides free, confidential mental health and support services specifically for post-secondary students: https://good2talk.ca/novascotia/",
        "metadata": {"category": "Student Resources", "name": "Good2Talk"}
    },
    {
        "content": "Togetherall: A safe, online community where people support each other anonymously to improve mental health: https://togetherall.com/en-ca/",
        "metadata": {"category": "Community", "name": "Togetherall"}
    },
    {
        "content": "Tranquility App: An app designed for Nova Scotians experiencing mild to moderate depression and anxiety: https://www.tranquility.app/novascotia",
        "metadata": {"category": "Mental Health", "name": "Tranquility App"}
    },
    {
        "content": "Be There: Helps you learn how to recognize when someone might be struggling with their mental health and how to safely support them: https://bethere.org/Home",
        "metadata": {"category": "Education", "name": "Be There"}
    },
    {
        "content": "NSCC Sexual Violence Support: For sexual violence support, resources, and counselling services at NSCC, visit: https://www.nscc.ca/student-experience/student-supports/wellness-counselling-services/sexual-violence-support/index.asp",
        "metadata": {"category": "Sexual Violence", "name": "NSCC Sexual Violence Support"}
    },
    {
        "content": "Avalon Centre & SANE Program: The Avalon Sexual Assault Centre and the Sexual Assault Nurse Examiner (SANE) program provide specialized care and support for sexual assault: https://avaloncentre.ca/sexual-assault-nurse-examiner-sane-program/",
        "metadata": {"category": "Sexual Violence", "name": "Avalon Centre & SANE"}
    },
    {
        "content": "Nova Scotia 211: Connects you to thousands of community and social services across the province for everyday needs and times of crisis: https://ns.211.ca/",
        "metadata": {"category": "Community Needs", "name": "NS 211"}
    },
    {
        "content": "811 Nova Scotia: For non-emergency health information, mental health advice, and speaking to a registered nurse, visit https://811.novascotia.ca/ or dial 811.",
        "metadata": {"category": "Health", "name": "811 Nova Scotia"}
    }
]

# --- 3. PROCESS AND INSERT ---
def seed_database():
    print("Starting data injection...")
    
    for resource in nscc_resources:
        text_content = resource["content"]
        
        print(f"Generating vector for: {resource['metadata']['name']}...")
        
        # New Google GenAI SDK syntax with the NEW embedding model
        response = gemini_client.models.embed_content(
            model="gemini-embedding-001",
            contents=text_content,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=768  # Forces the vector to fit our Supabase table
            )
        )
        
        # Extract the array of numbers
        vector = response.embeddings[0].values
        
        # Insert into Supabase
        data, count = supabase.table('nscc_wellness_docs').insert({
            "content": text_content,
            "metadata": resource["metadata"],
            "embedding": vector
        }).execute()
        
    print("✅ Success! All NSCC links and UI data are securely stored in Supabase.")

if __name__ == "__main__":
    seed_database()