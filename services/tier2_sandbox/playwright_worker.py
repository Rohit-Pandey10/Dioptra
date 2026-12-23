"""Playwright headless browser worker with strict SSRF protection and DOM feature extraction."""

import asyncio
import ipaddress
import logging
import math
import os
import re
import socket
import time
from urllib.parse import urljoin, urlparse

import tldextract
from bs4 import BeautifulSoup

from core.config import settings
from core.schemas import SandboxResult

logger = logging.getLogger(__name__)

# Concurrency semaphore for active tabs
_TAB_SEMAPHORE = asyncio.Semaphore(settings.PLAYWRIGHT_MAX_CONCURRENT_TABS)

# Blocked IP networks for SSRF prevention
DISALLOWED_NETWORKS: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = [
    ipaddress.ip_network("0.0.0.0/8"),  # Current network (RFC 1122)
    ipaddress.ip_network("10.0.0.0/8"),  # Private (RFC 1918)
    ipaddress.ip_network("127.0.0.0/8"),  # Loopback (RFC 1122)
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local / Cloud metadata (AWS, GCP, Azure)
    ipaddress.ip_network("172.16.0.0/12"),  # Private (RFC 1918)
    ipaddress.ip_network("192.168.0.0/16"),  # Private (RFC 1918)
    ipaddress.ip_network("100.64.0.0/10"),  # Carrier-grade NAT (RFC 6598)
    ipaddress.ip_network("192.0.0.0/24"),  # IETF protocol assignments
    ipaddress.ip_network("192.0.2.0/24"),  # TEST-NET-1
    ipaddress.ip_network("198.18.0.0/15"),  # Benchmark testing
    ipaddress.ip_network("198.51.100.0/24"),  # TEST-NET-2
    ipaddress.ip_network("203.0.113.0/24"),  # TEST-NET-3
    ipaddress.ip_network("224.0.0.0/4"),  # Multicast
    ipaddress.ip_network("240.0.0.0/4"),  # Reserved
    ipaddress.ip_network("255.255.255.255/32"),  # Broadcast
    # IPv6 ranges
    ipaddress.ip_network("::/128"),  # Unspecified
    ipaddress.ip_network("::1/128"),  # Loopback
    ipaddress.ip_network("fc00::/7"),  # Unique Local Address (ULA)
    ipaddress.ip_network("fe80::/10"),  # Link-local unicast
    ipaddress.ip_network("ff00::/8"),  # Multicast
]

# Regex to detect visible domains or URLs in anchor text (e.g. paypal.com or auth.paypal.com)
_DOMAIN_TEXT_RE = re.compile(
    r"(?:https?://)?(?:www\.)?([a-zA-Z0-9][-a-zA-Z0-9]*(?:\.[a-zA-Z0-9][-a-zA-Z0-9]*)*\.[a-zA-Z]{2,})",
    re.IGNORECASE,
)


_AUTH_LURE_RE = re.compile(
    r"\b(verify|suspended|sign\s*in|log\s*in|password|confirm|wallet|account|security|otp|2fa|credential)\b",
    re.IGNORECASE,
)

# Offline tldextract instance (never downloads PSL over the network at runtime)
_OFFLINE_TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=False)


def get_effective_domain(url: str) -> str:
    """Extract registered domain or IP host identifier from URL for comparison."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host:
        return ""

    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass

    ext = _OFFLINE_TLD_EXTRACT(url)
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}".lower()
    return host


def is_ssrf_safe(url: str, allow_localhost: bool = False) -> bool:
    """Validate that candidate URL uses allowed HTTP(S) scheme and does not resolve

    to private, loopback, link-local, cloud metadata, or reserved IP spaces.

    Args:
        url: URL string to check.
        allow_localhost: If True (e.g., in controlled local test fixtures), allows 127.0.0.1/localhost.

    Returns:
        True if URL is safe to fetch, False otherwise.
    """
    if not url or not isinstance(url, str):
        return False

    allow_local = allow_localhost or (os.environ.get("DIOPTRA_ALLOW_LOCALHOST") == "1")

    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False

    # Strictly allow only http and https schemes
    if parsed.scheme.lower() not in ("http", "https"):
        return False

    hostname = parsed.hostname
    if not hostname:
        return False

    hostname_lower = hostname.lower()

    # Check for localhost aliases
    if hostname_lower in ("localhost", "localhost.localdomain") or hostname_lower.endswith(
        ".localhost"
    ):
        return allow_local

    # Resolve IP addresses (handles both raw IP literals and DNS hostnames)
    try:
        # Check if hostname is already a raw IP literal
        ip_obj = ipaddress.ip_address(hostname)
        ip_list = [ip_obj]
    except ValueError:
        # Hostname is a domain, resolve via DNS
        try:
            addr_info = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
            ip_list = []
            for item in addr_info:
                sockaddr = item[4]
                ip_str = sockaddr[0]
                ip_list.append(ipaddress.ip_address(ip_str))
        except (socket.gaierror, socket.herror, OSError):
            # If DNS resolution fails here, it cannot be safely verified as a public IP
            return False

    if not ip_list:
        return False

    # Verify every resolved address
    for addr in ip_list:
        if allow_local and addr.is_loopback:
            continue

        if (
            addr.is_private
            or addr.is_loopback
            or addr.is_link_local
            or addr.is_multicast
            or addr.is_reserved
            or addr.is_unspecified
        ):
            return False

        for net in DISALLOWED_NETWORKS:
            if addr in net:
                return False

    return True


def extract_dom_indicators(html_content: str, current_url: str) -> dict:
    """Extract DOM structural indicators offline using BeautifulSoup.

    Preserves the original 6 keys and adds complementary structural features
    used by the calibrated LightGBM DOMScorer.
    """
    html_text = html_content or ""
    soup = BeautifulSoup(html_text, "html.parser")
    current_domain = get_effective_domain(current_url)
    page_is_https = urlparse(current_url).scheme.lower() == "https"

    # 1. Input indicators
    all_inputs = soup.find_all("input")
    password_inputs = [
        inp for inp in all_inputs if str(inp.get("type", "")).strip().lower() == "password"
    ]
    has_password_input = len(password_inputs) > 0
    password_count = len(password_inputs)
    hidden_input_count = sum(
        1 for inp in all_inputs if str(inp.get("type", "")).strip().lower() == "hidden"
    )
    email_input_count = sum(
        1
        for inp in all_inputs
        if str(inp.get("type", "")).strip().lower() == "email"
        or any(
            kw in f"{inp.get('name', '')} {inp.get('id', '')}".lower()
            for kw in ("email", "user", "login", "passwd")
        )
    )

    # 2. Form actions detection
    external_form_actions: list[str] = []
    insecure_form_count = 0
    null_or_empty_form_action_count = 0

    forms = soup.find_all("form")
    for form in forms:
        action = str(form.get("action", "")).strip()
        if not action or action.startswith("#") or action.lower().startswith("javascript:"):
            null_or_empty_form_action_count += 1
            continue
        resolved_action = urljoin(current_url, action)
        action_scheme = urlparse(resolved_action).scheme.lower()
        if action_scheme == "http" and page_is_https:
            insecure_form_count += 1
        elif action.lower().startswith("http://"):
            insecure_form_count += 1

        action_domain = get_effective_domain(resolved_action)
        if action_domain and current_domain and action_domain != current_domain:
            external_form_actions.append(resolved_action)

    # 3. Anchor text vs href domain mismatch + link ratios
    anchor_mismatches: list[dict[str, str]] = []
    anchors = soup.find_all("a", href=True)
    null_anchor_count = 0
    external_anchor_count = 0
    for a in anchors:
        href = str(a["href"]).strip()
        if not href or href.startswith("#") or href.lower().startswith("javascript:"):
            null_anchor_count += 1
            continue

        resolved_href = urljoin(current_url, href)
        href_domain = get_effective_domain(resolved_href)
        if href_domain and current_domain and href_domain != current_domain:
            external_anchor_count += 1

        visible_text = a.get_text(separator=" ", strip=True)
        match = _DOMAIN_TEXT_RE.search(visible_text)
        if match:
            claimed_domain_text = match.group(1).lower()
            claimed_domain = get_effective_domain(f"http://{claimed_domain_text}")

            if claimed_domain and href_domain and claimed_domain != href_domain:
                anchor_mismatches.append(
                    {
                        "visible_text": visible_text,
                        "claimed_domain": claimed_domain,
                        "href": resolved_href,
                        "target_domain": href_domain,
                    }
                )

    total_anchors = len(anchors)
    external_anchor_ratio = external_anchor_count / total_anchors if total_anchors else 0.0
    null_anchor_ratio = null_anchor_count / total_anchors if total_anchors else 0.0

    # 4. External scripts, resources, and favicon
    scripts = soup.find_all("script")
    script_srcs = [str(s.get("src", "")).strip() for s in scripts if s.get("src")]
    external_script_count = sum(
        1
        for src in script_srcs
        if (dom := get_effective_domain(urljoin(current_url, src)))
        and current_domain
        and dom != current_domain
    )
    external_script_ratio = external_script_count / len(script_srcs) if script_srcs else 0.0

    resource_urls: list[str] = []
    for img in soup.find_all("img", src=True):
        resource_urls.append(str(img["src"]).strip())
    external_favicon_flag = 0
    for link in soup.find_all("link", href=True):
        href = str(link["href"]).strip()
        resource_urls.append(href)
        rel_val = " ".join(link.get("rel", [])).lower() if isinstance(link.get("rel"), list) else str(link.get("rel", "")).lower()
        if "icon" in rel_val:
            fav_dom = get_effective_domain(urljoin(current_url, href))
            if fav_dom and current_domain and fav_dom != current_domain:
                external_favicon_flag = 1

    external_resource_count = sum(
        1
        for res in resource_urls
        if res
        and not res.startswith("data:")
        and (dom := get_effective_domain(urljoin(current_url, res)))
        and current_domain
        and dom != current_domain
    )
    external_resource_ratio = external_resource_count / len(resource_urls) if resource_urls else 0.0

    # 5. Structural cues (iframes, title, meta refresh, visible text, credential cues)
    iframe_count = len(soup.find_all(["iframe", "frame"]))
    title_tag = soup.find("title")
    title_text = title_tag.get_text(strip=True) if title_tag else ""
    missing_title_flag = 0 if title_text else 1

    meta_refresh_flag = 0
    for meta in soup.find_all("meta"):
        if str(meta.get("http-equiv", "")).strip().lower() == "refresh":
            meta_refresh_flag = 1
            break

    visible_text = soup.get_text(separator=" ", strip=True)
    html_len = len(html_text)
    html_length_log = round(math.log1p(html_len), 6)
    visible_text_ratio = round(min(1.0, len(visible_text) / max(1, html_len)), 6)
    auth_lure_cue_count = len(_AUTH_LURE_RE.findall(f"{title_text} {visible_text[:4000]}"))
    right_click_block_flag = 1 if re.search(r"oncontextmenu\s*=", html_text, re.I) else 0

    return {
        # Original 6 keys (kept 100% backwards-compatible)
        "has_password_input": has_password_input,
        "password_input_count": password_count,
        "external_form_actions": external_form_actions,
        "anchor_domain_mismatches": anchor_mismatches,
        "total_forms": len(forms),
        "total_anchors": total_anchors,
        # Extended structural DOM features
        "external_form_action_count": len(external_form_actions),
        "anchor_domain_mismatch_count": len(anchor_mismatches),
        "total_inputs": len(all_inputs),
        "hidden_input_count": hidden_input_count,
        "email_input_count": email_input_count,
        "insecure_form_count": insecure_form_count,
        "null_or_empty_form_action_count": null_or_empty_form_action_count,
        "external_anchor_ratio": round(external_anchor_ratio, 6),
        "null_anchor_ratio": round(null_anchor_ratio, 6),
        "external_script_ratio": round(external_script_ratio, 6),
        "external_resource_ratio": round(external_resource_ratio, 6),
        "external_favicon_flag": external_favicon_flag,
        "iframe_count": iframe_count,
        "missing_title_flag": missing_title_flag,
        "meta_refresh_flag": meta_refresh_flag,
        "script_tag_count": len(scripts),
        "html_length_log": html_length_log,
        "visible_text_ratio": visible_text_ratio,
        "auth_lure_cue_count": auth_lure_cue_count,
        "right_click_block_flag": right_click_block_flag,
    }


async def run_sandbox_investigation(
    url: str,
    allow_localhost: bool = False,
    timeout_sec: float | None = None,
) -> SandboxResult:
    """Execute headless Playwright navigation in a locked-down browser context.

    Enforces:
    1. Pre-navigation and per-redirect SSRF checks.
    2. Disabled downloads and service workers.
    3. Concurrency cap via tab semaphore.
    4. Hard navigation timeout (default 5.0s).
    5. Anti-evasion countermeasures (playwright-stealth).

    Returns:
        SandboxResult instance. Unreachable or invalid URLs return m_dom=0, never raise.
    """
    start_time = time.perf_counter()
    timeout = timeout_sec or settings.TIER2_NAVIGATION_TIMEOUT_SEC
    timeout_ms = int(timeout * 1000)

    # 1. Initial SSRF Guard
    if not is_ssrf_safe(url, allow_localhost=allow_localhost):
        return SandboxResult(
            url=url,
            reachable=False,
            m_dom=0,
            error_message="SSRF protection blocked navigation to target URL.",
            execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    # 2. Acquire concurrency semaphore
    async with _TAB_SEMAPHORE:
        browser = None
        context = None
        ssrf_violation: list[str] = []

        try:
            from playwright.async_api import async_playwright

            playwright_instance = await async_playwright().start()
        except Exception as exc:
            # Playwright not available in runtime
            return SandboxResult(
                url=url,
                reachable=False,
                m_dom=0,
                error_message=f"Playwright driver unavailable: {exc}",
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        try:
            browser = await playwright_instance.chromium.launch(
                headless=settings.PLAYWRIGHT_HEADLESS,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                ],
            )

            # Isolated fresh context per task: disable service workers and downloads
            context = await browser.new_context(
                service_workers="block",
                accept_downloads=False,
                ignore_https_errors=True,
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
                ),
            )

            page = await context.new_page()
            page.set_default_navigation_timeout(timeout_ms)
            page.set_default_timeout(timeout_ms)

            # Apply stealth scripts if enabled
            if settings.PLAYWRIGHT_STEALTH:
                try:
                    from playwright_stealth import stealth_async

                    await stealth_async(page)
                except Exception as stealth_err:
                    logger.debug("Stealth enhancement skipped: %s", stealth_err)

            # Intercept HTTP redirects via on_response to enforce SSRF check on every hop
            async def on_response_handler(resp):
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if loc:
                        redirect_target = urljoin(resp.url, loc)
                        if not is_ssrf_safe(redirect_target, allow_localhost=allow_localhost):
                            logger.warning("SSRF redirect blocked to: %s", redirect_target)
                            ssrf_violation.append(redirect_target)
                            try:
                                await page.close()
                            except Exception:
                                pass

            page.on("response", on_response_handler)

            # Route interception for general resource checks
            async def route_handler(route, request):
                req_url = request.url
                # Block file downloads and heavy media
                if request.resource_type in ("media", "font"):
                    await route.abort()
                    return

                # Re-verify SSRF on every requested URL
                if not is_ssrf_safe(req_url, allow_localhost=allow_localhost):
                    ssrf_violation.append(req_url)
                    await route.abort("blockedbyclient")
                    return

                await route.continue_()

            await page.route("**/*", route_handler)

            # Navigate to page
            response = await page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)

            if ssrf_violation:
                return SandboxResult(
                    url=url,
                    reachable=False,
                    m_dom=0,
                    error_message=f"SSRF violation intercepted during redirect to: {ssrf_violation[0]}",
                    execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
                )

            status_code = response.status if response else 200
            final_url = page.url
            html_content = await page.content()

            # Extract DOM indicators
            extracted = extract_dom_indicators(html_content, final_url)

            return SandboxResult(
                url=url,
                final_url=final_url,
                status_code=status_code,
                reachable=True,
                has_password_input=extracted["has_password_input"],
                external_form_actions=extracted["external_form_actions"],
                anchor_domain_mismatches=extracted["anchor_domain_mismatches"],
                dom_features=extracted,
                m_dom=1,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        except Exception as exc:
            # If route abort or response handler caught SSRF violation, report SSRF violation
            if ssrf_violation:
                err_msg = f"SSRF violation intercepted during redirect to: {ssrf_violation[0]}"
            else:
                err_msg = f"Navigation failed: {type(exc).__name__}: {str(exc)}"

            return SandboxResult(
                url=url,
                reachable=False,
                m_dom=0,
                error_message=err_msg,
                execution_time_ms=(time.perf_counter() - start_time) * 1000.0,
            )

        finally:
            # Clean up context and browser in finally block
            if context:
                try:
                    await context.close()
                except Exception:
                    pass
            if browser:
                try:
                    await browser.close()
                except Exception:
                    pass
            try:
                await playwright_instance.stop()
            except Exception:
                pass
