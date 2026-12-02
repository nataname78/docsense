"""
Client LLM unique pour DocSense.

Par defaut : Gemini (ou tout fournisseur compatible avec l'API OpenAI : Groq, OpenAI...),
choisi avec LLM_API_KEY, LLM_BASE_URL et LLM_MODEL. Mistral reste disponible avec
LLM_PROVIDER=mistral et MISTRAL_API_KEY.
Si LLM_PROVIDER n'est pas defini : Gemini quand LLM_API_KEY existe, sinon Mistral quand
MISTRAL_API_KEY existe. L'objet renvoye a la meme interface que le SDK Mistral
(chat.complete / chat.stream), donc le reste du code ne change pas.
"""
import json
import os
from types import SimpleNamespace

import httpx
from mistralai import Mistral as _MistralSDK
from mistralai.models.sdkerror import SDKError

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class _OpenAICompatChat:
    def __init__(self, api_key, base_url):
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def _body(self, model, messages, temperature, stream):
        # Le reste du code demande "mistral-small-latest" quand LLM_MODEL n'est pas defini :
        # avec un fournisseur compatible OpenAI, on prend alors le modele par defaut (Gemini).
        if not os.getenv("LLM_MODEL") and str(model).startswith("mistral"):
            model = DEFAULT_MODEL
        body = {"model": model, "messages": messages, "stream": stream}
        if temperature is not None:
            body["temperature"] = temperature
        # reasoning_effort n'existe que chez certains fournisseurs (Gemini 2.5...). Les autres
        # (OpenAI gpt-4o-mini, Groq...) renvoient une erreur 400 : on ne l'envoie par defaut que pour Gemini.
        default_effort = "low" if "generativelanguage.googleapis.com" in self._url else "off"
        effort = os.getenv("LLM_REASONING", default_effort)
        if effort and effort != "off":
            body["reasoning_effort"] = effort
        return body

    def complete(self, model, messages, temperature=None, max_tokens=None, **_):
        r = httpx.post(self._url, headers=self._headers, json=self._body(model, messages, temperature, False), timeout=120)
        if r.status_code >= 400:
            raise SDKError("API error occurred", r.status_code, r.text)
        content = r.json()["choices"][0]["message"].get("content") or ""
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def stream(self, model, messages, temperature=None, max_tokens=None, **_):
        with httpx.stream("POST", self._url, headers=self._headers,
                          json=self._body(model, messages, temperature, True), timeout=120) as r:
            if r.status_code >= 400:
                r.read()
                raise SDKError("API error occurred", r.status_code, r.text)
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    delta = json.loads(payload)["choices"][0].get("delta", {}).get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                yield SimpleNamespace(data=SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content=delta))]))


class _OpenAICompatClient:
    def __init__(self, api_key, base_url):
        self.chat = _OpenAICompatChat(api_key, base_url)


def Mistral(api_key=None, **kwargs):
    """Fabrique le client : Gemini (ou compatible OpenAI) par defaut, Mistral en option."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    mistral_key = api_key or os.getenv("MISTRAL_API_KEY")
    if provider not in ("openai", "mistral"):
        # Pas de choix explicite : Gemini d'abord, Mistral si c'est la seule cle disponible
        provider = "mistral" if (mistral_key and not os.getenv("LLM_API_KEY")) else "openai"
    if provider == "openai":
        key = os.getenv("LLM_API_KEY")
        if not key:
            raise RuntimeError(
                "Cle API manquante : mets LLM_API_KEY dans .env (cle Gemini gratuite sur "
                "aistudio.google.com/apikey). Pour utiliser Mistral : LLM_PROVIDER=mistral et MISTRAL_API_KEY."
            )
        return _OpenAICompatClient(key, os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL))
    return _MistralSDK(api_key=mistral_key, **kwargs)
