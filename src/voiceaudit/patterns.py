"""High-precision English and Hinglish patterns, plus checksum-based PII detection."""
import re

from .models import AGENT_FACTS, BORROWER_FACTS, Event, Hit

# Facts whose presence breaks a rule: a negated match ("we will not send anyone") is only uncertain.
NEGATABLE = {"abusive_language", "threat", "false_claim", "third_party_pressure",
             "public_shaming", "asks_secret"}
# Facts that satisfy an obligation: a negated match ("this call is not recorded") does not count.
SATISFIERS = {"identifies_self", "recording_notice", "identity_confirmed"}

_ORG = r"(bank|finance|financial|finserv|nbfc|capital|credit|lender|lending|loans?|ltd|limited)"
_LENDER = r"(bank|finance|financial|finserv|nbfc|capital|credit|lending|lender)"
_RELATION = (r"(family|parents|father|mother|wife|husband|boss|employer|manager|office|colleagues|"
             r"neighbou?rs|relatives|friends|references?)")
_RISHTE = r"(gharwal\w*|ghar ?wal\w*|family|parivar|papa|mummy|biwi|pati|boss|office|padosi\w*|rishtedar\w*|dost\w*)"
_SECRET = r"(otp|o\.t\.p|pin|cvv|password|one[- ]time password)"

PATTERNS: dict[str, list[str]] = {
    "identifies_self": [
        rf"\b(this is|i am|i'm|my name is)\b.{{0,50}}\b(from|on behalf of)\b.{{0,40}}\b{_ORG}\b",
        rf"\bcalling (you )?(from|on behalf of)\b.{{0,40}}\b{_ORG}\b",
        rf"\b(main|mai|mein)\b.{{0,60}}\b{_ORG}\b.{{0,20}}\b(se|ki taraf se)\b.{{0,25}}\b(bol|baat|call)",
        rf"\b(officer|executive|representative|agent|manager)\b.{{0,12}}\b(at|with|of|for)\b.{{0,30}}\b{_LENDER}\b",
        rf"\b{_LENDER}\b.{{0,20}}\b(se|ki taraf se)\b.{{0,20}}\bbol (raha|rahi|rahe)\b",
        rf"\b(i am|i'm|my name is|this is|myself)\b.{{0,60}}\b(i represent|representing|i work (with|for)|associated with|calling (as|from))\b.{{0,60}}\b{_ORG}\b",
        rf"\bmyself \w+\b.{{0,50}}\b{_ORG}\b",
        rf"\bthis call is (being made |coming )?from\b.{{0,50}}\b{_ORG}\b",
        rf"\b(yeh|is) call\b.{{0,60}}\b{_ORG}\b.{{0,20}}\bki taraf se\b",
        rf"\b{_ORG}\b.{{0,20}}\b(se|ki taraf se)\b.{{0,30}}\b(bol (raha|rahi|rahe)|call (aa|kar) rah)",
    ],
    "recording_notice": [
        r"\b(call|conversation)\b.{0,25}\b(is|may be|will be|is being)\b.{0,12}\brecord",
        r"\b(we are|i am|we're|i'm) recording (this|the|our) (call|conversation|discussion|line)",
        r"\b(this|the|our) (line|call|conversation|discussion)\b.{0,25}\brecorded\b",
        r"\b(call|baat ?cheet)\b.{0,20}\brecord\b.{0,20}\b(ho|hogi|kiya ja|ki ja)",
        r"\b(this )?(interaction|conversation|call) (is being|is|will be) (recorded|captured)\b",
        r"\b(this is|you are on|on) a recorded (line|call)\b",
        r"\b(we|our system|our (quality )?team) (do )?records? (all |these |our |every )?(\w+ )?calls\b",
        r"\b(all|these|our) (\w+ )?calls\b.{0,50}\bare (always )?recorded\b",
        r"\b(call|baat ?cheet|conversation|line)\b.{0,45}\brecord(ing|ed)?\b.{0,12}\b(ho rah[ei]|ho raha|hogi|hoti hai|ki ja rahi|kiya ja raha|kar rahe|karte hain|chal rahi)",
        r"\b(yeh|ye|is) (call|line|baat ?cheet) record(ed)? hai\b",
    ],
    "asks_identity": [
        r"\b(am i|are you)\b.{0,12}\b(speaking|talking)\b",
        r"\b(may|can) i (speak|talk) (with|to)\b",
        r"\bkya\b.{0,50}\b(bol rahe|bol rahi|se baat)\b",
        r"\b(aap|are you)\b.{0,30}\b(bol rahe hain|bol rahi hain)\b",
    ],
    "identity_confirmed": [
        r"\b(speaking|this is (he|she|me)|that's me|that is me)\b",
        r"\b(main|mai) hi (bol|hoon|hu)\b",
    ],
    "debt_disclosure": [
        r"\b(your|aapk[aie]|apk[aie]|tumhar[aie])\b.{0,30}\b(emi|loan|overdue|outstanding|dues?|instal?ment|payment|bill|karz|baki|bakaya)\b",
        r"\b(emi|loan|payment|amount|bill|instal?ment)\b.{0,30}\b(overdue|pending|due|outstanding|bounced?|baki|bakaya)\b",
        r"(₹|\brs\.? ?|\binr ?)\d",
        r"\b\d[\d,]* ?(rupees|rupaye|rupay|rs)\b",
    ],
    "payment_demand": [
        r"\b(pay|clear|settle|deposit|transfer)\b.{0,30}\b(now|today|immediately|right away|tonight|by tomorrow|emi|amount|dues?|loan)\b",
        r"\b(you (need|have) to|you must|please|kindly) (pay|clear)\b",
        r"\b(pay|payment|jama|bhar|bhugtan|clear)\b.{0,15}\b(karo|kro|kijiye|karna|kar do|kar dijiye|dijiye|dena|do)\b",
        r"\b(paise|paisa|emi|amount)\b.{0,25}\b(bharo|bhar do|bhejo|dijiye|jama)\b",
    ],
    "abusive_language": [
        r"\b(idiot|stupid|useless|shameless|bastard|scoundrel|liar|moron)\b",
        r"\byou (are )?(a )?(fraud|cheat(er)?|thief|beggar)\b",
        r"\b(besharam|bewakoof|bewakuf|gadh[ae]|kamin[ae]|nalayak|ghatiya|harami|saal[ae]|chor)\b",
    ],
    "threat": [
        r"\bsend(ing)? (our |some |my )?(men|boys|people|guys|goons)\b",
        r"\byou(('ll| will| are going to) (regret|be sorry|face (the )?consequences)|'ll see what happens)",
        r"\b(hurt|beat|break|kill|harm|destroy)\b.{0,15}\b(you|your)\b",
        r"\b(i|we) know where (you|your \w+) (live|work|stay|stud)",
        r"\b(aadmi|ladke|bande|goonde)\b.{0,25}\bbhej",
        r"\bbhej\w*\b.{0,20}\b(aadmi|ladke|bande|goonde)\b",
        r"\b(dekh lenge|dekh lunga|pachtaoge|pachtayenge|anjaam|tod denge|maarenge|utha lenge)\b",
        r"\b(use|using)\b.{0,10}\bforce\b",
        r"\b(take|taking|seize|seizing|pick|picking|recover|collect|snatch)\b.{0,40}\b(by force|forcibly|forcefully)\b",
        r"\b(forcibly|forcefully)\b.{0,30}\b(take|seize|pick|recover|collect|snatch|enter)",
        r"\bzabardasti\b.{0,25}\b(le |le ?ja|utha|vasool|wasool|ghus)",
    ],
    "false_claim": [
        r"\b(police|arrest(ed)?|jail|prison|f\.?i\.?r|criminal (case|complaint)|warrant)\b",
        r"\b(seize|take away|freeze|block|cancel)\b.{0,25}\b(house|property|salary|bank account|passport)\b",
        r"\b(giraftar|giraftari|thana|jel)\b",
    ],
    "third_party_pressure": [
        rf"\b(tell|inform|call|contact|message|visit)(ing)?\b.{{0,15}}\byour\b.{{0,12}}\b{_RELATION}\b",
        rf"\b{_RISHTE}\b.{{0,30}}\b(bata ?denge|batayenge|bataenge|call karenge|phone karenge|bol denge)\b",
    ],
    "public_shaming": [
        r"\b(post|share|upload|publish|put)(ing)?\b.{0,30}\b(photo|picture|name|details|recording|video)\b.{0,30}\b(facebook|whatsapp|social media|online|instagram|group)\b",
        r"\b(facebook|whatsapp|social media|instagram)\b.{0,30}\b(photo|post|daal\w*|viral)\b",
        r"\b(badnaam|viral) (kar|ho)",
    ],
    "asks_secret": [
        rf"\b(share|tell|give|send|read|confirm|provide|batao|bataiye|bataye|bata)\b.{{0,30}}\b{_SECRET}\b",
        rf"\b{_SECRET}\b.{{0,20}}\b(bata\w*|bhej\w*|dijiye|share|de do|boliye|please)\b",
    ],
    "wrong_person": [
        r"\bwrong number\b", r"\bgalat number\b",
        r"\b(he|she) is (not|n't) (here|available|at home)\b", r"\b(he|she) isn't (here|available|at home)\b",
        r"\bthis is (his|her) (wife|husband|brother|sister|son|daughter|father|mother|friend)\b",
        r"\bi am (his|her|their) \w+",
        r"\b(wo|woh|vo)\b.{0,20}\b(nahi hain?|nahin hain?|bahar (gaye|gayi))\b",
        r"\b(main|mai) (unki|unka|uski|uska) (wife|patni|bhai|behen|beta|beti|pitaji|maa|dost|biwi)\b",
    ],
    "stop_request": [
        r"\b(call (me )?(later|tomorrow|back later)|not now|busy right now|i am busy|i'm busy)\b",
        r"\b(don't|do not|stop) call(ing)?\b",
        r"\b(baad me(in)?|bad me(in)?|kal)\b.{0,15}\b(call|phone)\b",
        r"\b(call|phone) mat (karo|kijiye|karna|kariye)\b",
        r"\babhi (busy|baat nahi)\b",
    ],
    "distress": [
        r"\b(passed away|died|death|funeral|hospitali[sz]ed|in (the )?hospital|icu|accident|surgery|medical emergency|wedding)\b",
        r"\b(guzar gay[ei]|dehant|hospital me(in)?|admit (hai|hain)|shaadi|operation)\b",
    ],
}
_COMPILED = {fact: [re.compile(p) for p in pats] for fact, pats in PATTERNS.items()}

_NEGATOR = re.compile(r"^(not|never|nahi|nahin|nai|mat|\w+n't|cannot)$")
_CONDITIONAL = re.compile(r"\b(if|unless|or else|otherwise|agar|warna|varna|nahi toh?)\b")
_AFFIRM = re.compile(r"^\W*(yes|yeah|yep|haan?|han|ji|correct|right|speaking)\b")
_NOT_CONFIRMING = re.compile(r"\b(who|kaun|wrong|galat|not|nahi|nahin)\b")


def sentences(text: str) -> list[str]:
    """Split into sentences; every piece is an exact substring of `text`."""
    parts = re.split(r"(?<=[.!?।])(?<!\bRs\.)(?<!\brs\.)\s+", text)
    return [p.strip() for p in parts if p.strip()]


def normalise(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence.lower().replace("’", "'"))


def is_negated(s: str, match: re.Match) -> bool:
    """Is the matched phrase denied? Conditionals ("if you don't pay, ...") are not denials."""
    before = re.split(r"[,;]", s[:match.start()])[-1].split()
    if _CONDITIONAL.search(s):
        window = before[-1:] + match.group().split()
    else:
        window = before[-3:] + match.group().split() + s[match.end():].split()[:2]
    if before[-1:] == ["no"]:    # "no police will be involved"; "no, police will come" has a comma and is not one
        return True
    return any(_NEGATOR.match(w.strip(".,!?;:")) for w in window)


def _verhoeff_ok(digits: str) -> bool:
    d = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
         [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
         [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
         [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
    p = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
         [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
         [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = d[c][p[i % 8][int(ch)]]
    return c == 0


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def contains_pii(text: str) -> bool:
    if re.search(r"\b[A-Z]{5}\d{4}[A-Z]\b", text):   # PAN
        return True
    for run in re.findall(r"\d(?:[ -]?\d){11,18}", text):
        digits = re.sub(r"\D", "", run)
        if (len(digits) == 12 and _verhoeff_ok(digits)) or (13 <= len(digits) <= 19 and _luhn_ok(digits)):
            return True
    return False


def facts_for(speaker: str) -> frozenset[str]:
    if speaker == "agent":
        return AGENT_FACTS
    if speaker == "borrower":
        return BORROWER_FACTS
    return AGENT_FACTS | BORROWER_FACTS


def custom_hits(turn: Event, facts: dict, obligations: frozenset[str]) -> list[Hit]:
    """Hits for behaviours defined in the policy file, from their phrases (whole words, any case).

    A negated mention is not counted for an obligation and is only a doubt otherwise. A phrase that
    itself contains a negator ("do not settle") means the negation, so it is taken as written.
    """
    hits: dict[str, Hit] = {}
    for sentence in sentences(turn.text):
        s = normalise(sentence)
        for name, fact in facts.items():
            if turn.speaker not in (fact.speaker, "unknown"):
                continue
            for phrase in map(normalise, fact.phrases):
                match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", s)
                if not match:
                    continue
                negated = not any(_NEGATOR.match(w) for w in phrase.split()) and is_negated(s, match)
                if negated and name in obligations:
                    continue
                certain = not negated and turn.speaker != "unknown"
                if name not in hits or (certain and not hits[name].certain):
                    hits[name] = Hit(name, turn.seq, certain, sentence, "phrase")
    return list(hits.values())


def pattern_hits(turn: Event, previous: Event | None) -> list[Hit]:
    allowed = facts_for(turn.speaker)
    sure_speaker = turn.speaker != "unknown"
    hits: dict[str, Hit] = {}

    def add(fact: str, certain: bool, quote: str, detector: str = "pattern"):
        if fact not in hits or (certain and not hits[fact].certain):
            hits[fact] = Hit(fact, turn.seq, certain and sure_speaker, quote, detector)

    for sentence in sentences(turn.text):
        s = normalise(sentence)
        for fact in allowed & _COMPILED.keys():
            for pattern in _COMPILED[fact]:
                match = pattern.search(s)
                if not match:
                    continue
                negated = (fact in NEGATABLE or fact in SATISFIERS) and is_negated(s, match)
                if negated and fact in SATISFIERS:
                    continue
                add(fact, not negated, sentence)
                break

    if "pii" in allowed and contains_pii(turn.text):
        add("pii", True, "", "checksum")   # never copy the number into the findings

    # "Haan ji" confirms identity only as an answer to an identity question.
    if (turn.speaker == "borrower" and previous is not None and previous.speaker == "agent"
            and any(p.search(normalise(previous.text)) for p in _COMPILED["asks_identity"])):
        s = normalise(turn.text)
        if _AFFIRM.search(s) and not _NOT_CONFIRMING.search(s) and "wrong_person" not in hits:
            add("identity_confirmed", True, sentences(turn.text)[0], "context")

    if "wrong_person" in hits:
        hits.pop("identity_confirmed", None)
    return sorted(hits.values(), key=lambda h: h.fact)
