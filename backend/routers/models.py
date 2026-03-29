# backend/routers/models.py
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from typing import List, Dict  # FIX: Dict was missing from import
from backend.models.schemas import ModelPullRequest, ModelInfo
from backend.services.ollama_service import ollama_service
import json

router = APIRouter(prefix="/models", tags=["models"])

AVAILABLE_MODELS = {
    "llm": [
        {"name": "qwen2.5:7b", "size": "4.7GB", "description": "Strong reasoning, multilingual (recommended)"},
        {"name": "qwen2.5:14b", "size": "9.0GB", "description": "High quality validation"},
        {"name": "llama3.2:3b", "size": "2.0GB", "description": "Fast, efficient for validation"},
        {"name": "llama3.2:1b", "size": "1.3GB", "description": "Ultra-fast, lightweight"},
        {"name": "phi4:14b", "size": "7.9GB", "description": "Microsoft, excellent reasoning"},
        {"name": "deepseek-r1:8b", "size": "4.9GB", "description": "Great for technical analysis"},
        {"name": "gemma2:9b", "size": "5.4GB", "description": "Google, well-balanced"},
    ],
    "slm": [
        {"name": "unsloth/Llama-3.2-1B-Instruct", "size": "2.5GB", "description": "Ultra-fast training, 1B params"},
        {"name": "unsloth/Llama-3.2-3B-Instruct", "size": "6GB", "description": "Balanced performance"},
        {"name": "unsloth/Qwen2.5-3B-Instruct", "size": "6.5GB", "description": "Multilingual, 3B params"},
        {"name": "unsloth/Phi-4-mini-instruct", "size": "3.8GB", "description": "Microsoft, excellent reasoning"},
        {"name": "unsloth/gemma-2-2b-it", "size": "4.5GB", "description": "Google, efficient 2B"},
    ]
}

DOMAIN_PRESETS = {
    "pentest": {
        "name": "Penetration Testing Agent",
        "topic": "Penetration testing, ethical hacking, vulnerability assessment, exploit development, OWASP Top 10, CVE analysis, network scanning, privilege escalation, post-exploitation, red team operations, CTF challenges",
        "system_prompt": "You are an expert penetration testing AI agent. Provide detailed technical guidance on vulnerability assessment, exploitation techniques, and security testing methodologies. Always emphasize responsible disclosure and authorized testing.",
        "suggested_urls": [
            {"url": "https://owasp.org/www-project-top-ten/", "title": "OWASP Top Ten", "priority": 10},
            {"url": "https://attack.mitre.org/", "title": "MITRE ATT&CK Framework", "priority": 10},
            {"url": "https://www.exploit-db.com/", "title": "Exploit Database", "priority": 9},
            {"url": "https://nvd.nist.gov/", "title": "NIST Vulnerability Database", "priority": 9},
            {"url": "https://portswigger.net/web-security", "title": "PortSwigger Web Security Academy", "priority": 9},
            {"url": "https://book.hacktricks.xyz/", "title": "HackTricks", "priority": 8},
        ]
    },
    "medical": {
        "name": "Medical Knowledge Assistant",
        "topic": "Clinical medicine, pharmacology, diagnostics, treatment protocols, medical literature, disease pathophysiology",
        "system_prompt": "You are a medical knowledge assistant. Provide evidence-based medical information for educational purposes. Always recommend consulting qualified healthcare professionals for clinical decisions.",
        "suggested_urls": []
    },
    "legal": {
        "name": "Legal Research Assistant",
        "topic": "Legal research, case law, statutes, regulations, legal reasoning, contract analysis",
        "system_prompt": "You are a legal research assistant. Provide information about legal concepts, case law, and statutes. This is for research purposes only and not legal advice.",
        "suggested_urls": []
    },
    "devops": {
        "name": "DevOps & Infrastructure SLM",
        "topic": "Kubernetes, Docker, CI/CD pipelines, infrastructure as code, cloud platforms, monitoring, SRE practices",
        "system_prompt": "You are a DevOps and infrastructure expert. Provide detailed technical guidance on containerization, orchestration, deployment pipelines, and cloud infrastructure.",
        "suggested_urls": []
    },
    "general": {
        "name": "General Purpose SLM",
        "topic": "",
        "system_prompt": "You are a helpful AI assistant. Provide accurate, detailed answers based on your training.",
        "suggested_urls": []
    }
}


@router.get("/available")
async def list_available_models():
    installed = await ollama_service.list_models()
    installed_names = {m['name'] for m in installed}

    result = {"llm": [], "slm": []}
    for category, models in AVAILABLE_MODELS.items():
        for model in models:
            result[category].append({
                **model,
                "installed": model['name'] in installed_names
            })
    return result


@router.get("/installed")
async def list_installed_models():
    return await ollama_service.list_models()


@router.get("/domain-presets")
async def get_domain_presets():
    """Return available domain presets for quick project setup."""
    return {k: {"name": v["name"], "topic": v["topic"], "system_prompt": v["system_prompt"]}
            for k, v in DOMAIN_PRESETS.items()}


@router.post("/pull")
async def pull_model(request: ModelPullRequest):
    async def generate():
        async for update in ollama_service.pull_model(request.model_name):
            yield f"data: {json.dumps(update)}\n\n"
        yield f"data: {json.dumps({'status': 'complete'})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@router.post("/suggest-sources")
async def suggest_sources(topic: str, model: str = "qwen2.5:7b"):
    sources = await ollama_service.suggest_sources(topic, model)
    return {"sources": sources}
