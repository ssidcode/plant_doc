"""Treatment guidance knowledge base.

The guidance is general integrated-pest-management (IPM) advice gathered from
standard extension-service recommendations. Chemical names are *active
ingredients*, not brands. Doses, timings and legality vary by country, crop
stage and label, so the app always tells the farmer to follow the product
label and to confirm with a local agriculture officer (in India: the nearest
Krishi Vigyan Kendra, or the Kisan Call Centre at 1800-180-1551).
"""

from .classes import is_healthy, split_label

DISCLAIMER = (
    "This is AI-assisted guidance, not a lab diagnosis. Confirm with a local "
    "agriculture officer or Krishi Vigyan Kendra (Kisan Call Centre: 1800-180-1551) "
    "before spraying. Always follow the product label for dose, interval, protective "
    "gear and the pre-harvest interval."
)

# key: disease part of the class name -> guidance
KB = {
    "Apple_scab": dict(
        cause="Fungus (Venturia inaequalis)",
        symptoms="Olive-green to black velvety spots on leaves and fruit; leaves may yellow and drop.",
        cultural=["Rake and destroy fallen leaves in autumn (the fungus overwinters there).",
                  "Prune the canopy so it dries quickly after rain.",
                  "Plant scab-resistant varieties when replanting."],
        organic=["Sulfur or lime-sulfur sprays from green-tip stage in wet weather."],
        chemical=["Protectant: captan or mancozeb.",
                  "Curative/systemic: myclobutanil or difenoconazole, rotated to avoid resistance."],
        prevention="Start sprays at bud break during rainy spells; most infection happens in spring.",
    ),
    "Black_rot": dict(
        cause="Fungus (Botryosphaeria obtusa in apple; Guignardia bidwellii in grape)",
        symptoms="Brown leaf spots with purple margins ('frog-eye'); shrivelled black 'mummy' fruit.",
        cultural=["Remove mummified fruit and dead/cankered wood.",
                  "Improve air flow by pruning; keep weeds down."],
        organic=["Copper-based sprays as a protectant (watch for leaf burn in hot weather)."],
        chemical=["Captan or mancozeb as protectant.",
                  "Myclobutanil or thiophanate-methyl during high-risk periods."],
        prevention="Sanitation is the most effective control: inoculum lives on mummies and cankers.",
    ),
    "Cedar_apple_rust": dict(
        cause="Fungus (Gymnosporangium juniperi-virginianae) that alternates between apple and juniper",
        symptoms="Bright yellow-orange spots on upper leaf surface, later with tube-like structures underneath.",
        cultural=["Remove nearby juniper/red cedar hosts where practical.",
                  "Use rust-resistant apple varieties."],
        organic=["Sulfur sprays from pink bud to petal fall."],
        chemical=["Myclobutanil or mancozeb from pink bud through ~4 weeks after bloom."],
        prevention="Protect new leaves in spring when juniper galls release spores after rain.",
    ),
    "Powdery_mildew": dict(
        cause="Fungus (Podosphaera spp.)",
        symptoms="White powdery patches on leaf surfaces; leaves curl, yellow and dry.",
        cultural=["Increase spacing and sunlight; avoid excess nitrogen.",
                  "Remove heavily infected leaves."],
        organic=["Wettable sulfur, potassium bicarbonate, or neem oil sprays.",
                 "Milk spray (1 part milk : 9 parts water) is a low-cost option for light infection."],
        chemical=["Myclobutanil, hexaconazole or azoxystrobin, rotated between groups."],
        prevention="Spray at first sign; mildew spreads in warm days with humid nights (it does not need rain).",
    ),
    "Cercospora_leaf_spot Gray_leaf_spot": dict(
        cause="Fungus (Cercospora zeae-maydis)",
        symptoms="Long, narrow, rectangular grey-tan lesions running between leaf veins.",
        cultural=["Rotate away from maize for at least one season.",
                  "Bury or remove infected crop residue.",
                  "Grow tolerant hybrids."],
        organic=["Few effective organic options; focus on rotation and residue management."],
        chemical=["Azoxystrobin, pyraclostrobin or propiconazole near tasseling if disease is moving up the plant."],
        prevention="Risk is highest with continuous maize, minimum tillage and humid weather.",
    ),
    "Common_rust_": dict(
        cause="Fungus (Puccinia sorghi)",
        symptoms="Small, powdery, brick-red pustules on both leaf surfaces.",
        cultural=["Plant resistant hybrids; sow early to escape peak spore load."],
        organic=["No reliable organic cure; maintain plant vigour."],
        chemical=["Triazole (propiconazole, tebuconazole) or strobilurin if pustules appear before tasseling."],
        prevention="Usually minor on field maize; spray only on susceptible hybrids with early infection.",
    ),
    "Northern_Leaf_Blight": dict(
        cause="Fungus (Exserohilum turcicum)",
        symptoms="Long cigar-shaped grey-green to tan lesions (2.5–15 cm).",
        cultural=["Crop rotation and residue burial.", "Resistant hybrids."],
        organic=["Trichoderma-based bio-fungicides can reduce residue inoculum."],
        chemical=["Azoxystrobin + propiconazole, or mancozeb, at first lesions on the upper leaves."],
        prevention="Scout before tasseling; yield loss is greatest when the ear leaf is infected early.",
    ),
    "Esca_(Black_Measles)": dict(
        cause="Fungal trunk-disease complex (Phaeomoniella, Phaeoacremonium spp.)",
        symptoms="'Tiger-stripe' yellow/red patches between veins; dark spots on berries; vine dieback.",
        cultural=["Cut out infected wood well below visible staining and burn it.",
                  "Prune in dry weather and seal large pruning wounds."],
        organic=["Trichoderma-based wound protectants after pruning."],
        chemical=["No curative spray exists; wound protection is the main tool."],
        prevention="Infection enters through pruning wounds; protect wounds every season.",
    ),
    "Leaf_blight_(Isariopsis_Leaf_Spot)": dict(
        cause="Fungus (Pseudocercospora vitis)",
        symptoms="Irregular dark-brown spots on older leaves, which may merge and cause leaf drop.",
        cultural=["Remove infected leaves; improve canopy ventilation."],
        organic=["Copper oxychloride or Bordeaux mixture (1%)."],
        chemical=["Mancozeb or carbendazim + mancozeb as per label."],
        prevention="Worse in warm, humid conditions late in the season.",
    ),
    "Haunglongbing_(Citrus_greening)": dict(
        cause="Bacterium (Candidatus Liberibacter asiaticus) spread by the Asian citrus psyllid",
        symptoms="Blotchy, asymmetric yellow mottling; small lopsided bitter fruit; twig dieback.",
        cultural=["There is no cure: remove and destroy confirmed infected trees to protect the orchard.",
                  "Plant only certified disease-free nursery stock."],
        organic=["Neem oil or horticultural oil to suppress psyllids on new flush."],
        chemical=["Control psyllids with systemic insecticides (e.g. imidacloprid, thiamethoxam) as per label, especially on new flush."],
        prevention="Inspect new flush for psyllids regularly; coordinate psyllid control with neighbours.",
    ),
    "Bacterial_spot": dict(
        cause="Bacterium (Xanthomonas spp.)",
        symptoms="Small water-soaked spots turning dark brown, often with a yellow halo; spots on fruit.",
        cultural=["Use certified disease-free seed/transplants (hot-water seed treatment for tomato/pepper).",
                  "Avoid overhead irrigation and working in the field when plants are wet.",
                  "Rotate with non-host crops for 2–3 years."],
        organic=["Copper-based bactericides (copper hydroxide / copper oxychloride)."],
        chemical=["Copper + mancozeb tank mix improves copper efficacy.",
                  "Streptocycline (where permitted) only on recommendation of an officer."],
        prevention="Bacteria spread by splashing water; start protectant sprays before monsoon peaks.",
    ),
    "Early_blight": dict(
        cause="Fungus (Alternaria solani)",
        symptoms="Brown spots with concentric 'target' rings on older leaves, often with a yellow halo.",
        cultural=["Remove lower infected leaves; mulch to stop soil splash.",
                  "Rotate crops (avoid tomato/potato/brinjal for 2 years).",
                  "Keep plants well-fed: stressed plants get worse infection."],
        organic=["Trichoderma or Bacillus subtilis-based bio-fungicides; copper sprays."],
        chemical=["Mancozeb or chlorothalonil as protectant.",
                  "Azoxystrobin or difenoconazole for active infection, rotated."],
        prevention="Begins on the oldest leaves; scout bottom leaves weekly.",
    ),
    "Late_blight": dict(
        cause="Water mould / oomycete (Phytophthora infestans)",
        symptoms="Large, dark, water-soaked patches; white fuzzy growth under leaves in humid weather; spreads very fast.",
        cultural=["Act immediately: remove and destroy (do not compost) infected plants.",
                  "Avoid overhead irrigation; destroy volunteer plants and cull piles."],
        organic=["Copper fungicides as a protectant only (they do not cure existing infection)."],
        chemical=["Metalaxyl + mancozeb, cymoxanil + mancozeb, or dimethomorph, as per label.",
                  "Rotate modes of action; metalaxyl resistance is common."],
        prevention="Cool, wet, cloudy weather is the danger signal: spray protectively before it.",
    ),
    "Leaf_scorch": dict(
        cause="Fungus (Diplocarpon earlianum)",
        symptoms="Many small purple blotches that merge; leaf edges look burned.",
        cultural=["Remove old infected leaves after harvest (renovation).",
                  "Use drip irrigation; avoid crowding."],
        organic=["Copper sprays in early season."],
        chemical=["Captan or myclobutanil from early bloom as per label."],
        prevention="Plant certified clean runners; replace beds every 3–4 years.",
    ),
    "Leaf_Mold": dict(
        cause="Fungus (Passalora fulva), common in polyhouses",
        symptoms="Pale yellow patches on upper surface with olive-green velvety mould underneath.",
        cultural=["Lower humidity below ~85%: ventilate, space plants, prune lower leaves.",
                  "Water early in the day at the base."],
        organic=["Copper-based sprays; Bacillus subtilis products."],
        chemical=["Chlorothalonil or mancozeb; difenoconazole for severe cases."],
        prevention="Humidity control is the key; resistant varieties exist for polyhouse growers.",
    ),
    "Septoria_leaf_spot": dict(
        cause="Fungus (Septoria lycopersici)",
        symptoms="Many small round spots with dark borders and grey-white centres with tiny black dots.",
        cultural=["Remove infected lower leaves; mulch; stake plants for airflow.",
                  "Rotate crops and clear plant debris after harvest."],
        organic=["Copper fungicides at first symptoms."],
        chemical=["Chlorothalonil or mancozeb at 7–10 day intervals in wet weather."],
        prevention="Spores splash from soil and debris; avoid wetting the leaves.",
    ),
    "Spider_mites Two-spotted_spider_mite": dict(
        cause="Pest: two-spotted spider mite (Tetranychus urticae), not a disease",
        symptoms="Fine yellow stippling, bronzing, and fine webbing under leaves in hot dry weather.",
        cultural=["Spray water under the leaves to knock mites off; remove heavily infested leaves.",
                  "Avoid dusty conditions and water-stress."],
        organic=["Neem oil or insecticidal soap, covering leaf undersides.",
                 "Release predatory mites (Phytoseiulus persimilis) in protected cultivation."],
        chemical=["Miticides such as abamectin, spiromesifen or fenpyroximate, rotating groups."],
        prevention="Broad-spectrum insecticides kill mite predators and can trigger outbreaks.",
    ),
    "Target_Spot": dict(
        cause="Fungus (Corynespora cassiicola)",
        symptoms="Brown spots with light centres and concentric rings, also on stems and fruit.",
        cultural=["Prune lower leaves, improve airflow, remove crop debris."],
        organic=["Copper fungicides; Bacillus-based bio-fungicides."],
        chemical=["Chlorothalonil, mancozeb, or azoxystrobin/difenoconazole, rotated."],
        prevention="Warm humid weather favours it; scout the lower canopy.",
    ),
    "Tomato_Yellow_Leaf_Curl_Virus": dict(
        cause="Virus (TYLCV, a begomovirus) spread by whiteflies",
        symptoms="Upward-curling, small, yellow-edged leaves; stunted plants; flower drop.",
        cultural=["No cure: uproot and destroy infected plants early.",
                  "Use insect-proof nursery netting, yellow sticky traps and resistant varieties.",
                  "Remove weed hosts around the field."],
        organic=["Neem oil / neem seed kernel extract to reduce whitefly numbers."],
        chemical=["Control whitefly with systemic insecticides (e.g. imidacloprid, thiamethoxam, cyantraniliprole) as per label, rotating groups."],
        prevention="Protect seedlings for the first 4–6 weeks; infection at that stage causes the biggest losses.",
    ),
    "Tomato_mosaic_virus": dict(
        cause="Virus (Tomato mosaic virus, a tobamovirus) spread by contact and tools",
        symptoms="Light/dark green mosaic, mottling, fern-like or distorted leaves.",
        cultural=["No cure: remove infected plants carefully and bag them.",
                  "Disinfect tools and hands (soap or 10% milk solution / skim-milk dip) between plants.",
                  "Use resistant varieties and clean seed; don't use tobacco while handling plants."],
        organic=["No spray cures viruses; prevention only."],
        chemical=["No chemical cure."],
        prevention="The virus survives in debris and on tools for long periods; hygiene is the control.",
    ),
}

HEALTHY = dict(
    cause="No disease detected",
    symptoms="Leaf appears healthy.",
    cultural=["Continue regular scouting (once a week).",
              "Keep balanced fertiliser and watering; avoid wetting leaves late in the day."],
    organic=["No treatment needed."],
    chemical=["No treatment needed. Avoid unnecessary sprays."],
    prevention="Early detection is cheaper than cure: re-check after rain or humid spells.",
)


def severity_grade(lesion_pct: float, diseased: bool = False) -> tuple[str, str]:
    """Map % of leaf area that is infected to a grade + advice line."""
    if lesion_pct < 1:
        if diseased:
            return "Low / diffuse", ("Disease signs detected but little distinct lesion area. Check the plant closely "
                                     "and start cultural / organic measures.")
        return "None / trace", "No visible lesions of significance."
    if lesion_pct < 5:
        return "Low", "Early stage. Remove affected leaves and start cultural / organic measures."
    if lesion_pct < 20:
        return "Moderate", "Spreading. Combine sanitation with a recommended spray programme."
    if lesion_pct < 50:
        return "High", "Serious. Spray promptly and remove badly affected leaves; check neighbouring plants."
    return "Severe", "Leaf is largely lost. Remove it; protect the rest of the plant/field and seek expert advice."


def get_guidance(class_name: str, lesion_pct: float) -> dict:
    crop, disease = split_label(class_name)
    if is_healthy(class_name):
        info = dict(HEALTHY)
    else:
        key = class_name.split("___", 1)[1]
        info = dict(KB.get(key, {}))
        if not info:  # should never happen for PlantVillage classes
            info = dict(cause="Unknown", symptoms="", cultural=[], organic=[], chemical=[], prevention="")
    diseased = not is_healthy(class_name)
    grade, action = severity_grade(lesion_pct if diseased else 0.0, diseased)
    info.update(crop=crop, disease=disease, severity=grade, action=action, disclaimer=DISCLAIMER)
    return info
