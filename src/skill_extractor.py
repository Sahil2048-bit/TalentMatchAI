import re

# canonical skill -> ways it can be written in text
SKILLS = {
    "python": ["python"], "java": ["java"], "javascript": ["javascript", "js"],
    "typescript": ["typescript"], "c++": ["c++"], "c#": ["c#"],
    "sql": ["sql"], "mysql": ["mysql"], "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb"], "nosql": ["nosql"], "excel": ["excel"],
    "power bi": ["power bi", "powerbi"], "tableau": ["tableau"],
    "pandas": ["pandas"], "numpy": ["numpy"], "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"], "pytorch": ["pytorch"], "keras": ["keras"],
    "machine learning": ["machine learning"], "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision"], "statistics": ["statistics", "statistical"],
    "data analysis": ["data analysis", "data analytics"],
    "data visualization": ["data visualization", "data visualisation"],
    "etl": ["etl"], "spark": ["spark", "pyspark"], "hadoop": ["hadoop"],
    "aws": ["aws", "amazon web services"], "azure": ["azure"],
    "gcp": ["gcp", "google cloud"], "docker": ["docker"], "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github"], "linux": ["linux"], "ci/cd": ["ci/cd", "jenkins"],
    "rest api": ["rest api", "restful", "rest apis"], "flask": ["flask"],
    "django": ["django"], "fastapi": ["fastapi"], "streamlit": ["streamlit"],
    "react": ["react", "reactjs", "react.js"], "angular": ["angular"],
    "node.js": ["node.js", "nodejs"], "html": ["html"], "css": ["css"],
    ".net": ["dotnet", "asp.net", ".net"], "spring": ["spring boot", "spring"],
    "agile": ["agile", "scrum"], "jira": ["jira"],
    "cybersecurity": ["cybersecurity", "cyber security", "information security"],
    "networking": ["networking", "tcp/ip"], "sap": ["sap"],
    "selenium": ["selenium"], "testing": ["testing", "qa"],
    "communication": ["communication"], "leadership": ["leadership"],
    "project management": ["project management"],    "windows server": ["windows server"], "active directory": ["active directory"],
    "vmware": ["vmware", "vsphere"],
    "virtualization": ["virtualization", "virtualisation"],
    "firewall": ["firewall", "firewalls"], "vpn": ["vpn"],
    "dns": ["dns"], "dhcp": ["dhcp"], "cisco": ["cisco"],
    "siem": ["siem", "splunk"],
    "vulnerability management": ["vulnerability management", "vulnerability scanning", "nessus", "qualys"],
    "incident response": ["incident response"],
    "disaster recovery": ["disaster recovery"], "backup": ["backup", "backups"],
    "troubleshooting": ["troubleshooting", "troubleshoot"],
    "help desk": ["help desk", "helpdesk", "service desk"],
    "itil": ["itil"], "servicenow": ["servicenow"],
    "office 365": ["office 365", "microsoft 365", "o365"],
    "powershell": ["powershell"], "bash": ["bash", "shell scripting"],
    "unix": ["unix"], "oracle": ["oracle"],
    "sql server": ["sql server", "mssql"], "vba": ["vba"],
    "risk management": ["risk management"], "compliance": ["compliance"],
    "documentation": ["documentation"], "customer service": ["customer service"],
    "problem solving": ["problem solving", "problem-solving"],
    "teamwork": ["teamwork", "team player"],
}


def _build_patterns():
    patterns = {}
    for skill, aliases in SKILLS.items():
        alt = "|".join(re.escape(a) for a in aliases)
        patterns[skill] = re.compile(rf"(?<![a-z0-9+#]){alt}(?![a-z0-9+#])")
    return patterns


PATTERNS = _build_patterns()


def extract_skills(text):
    """Return the set of known skills found in the text."""
    text = str(text).lower()
    return {skill for skill, pat in PATTERNS.items() if pat.search(text)}


def skill_gap(resume_text, job_text):
    """Compare resume skills with job skills."""
    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)
    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    pct = round(100 * len(matched) / len(job_skills)) if job_skills else 0
    return {"matched": matched, "missing": missing, "match_pct": pct}