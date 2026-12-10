# HydroLoop v0 draft: voiceover script

Matches `captures/video/hydroloop_v0_draft.mp4` (4:40, no audio). Speak slowly and clearly: about
**2 words per second**, so each part fits its slot with a short pause at the fades. Times are
`minutes:seconds` from the start of the video.

Speakers: **Mithuna**, **Monika**, **Sibisakthivel**, **Vikash** (about a minute each).

Ground rules for everyone (so nothing we say overclaims):
- Say **"simulated"** for the ESP32 and pump, never "our system turned the pump on".
- Say **"suspected microplastics"** when talking about counts.
- **Don't give any accuracy number for the AI model (YOLO).**
- The only accuracy numbers we use are the OpenCV ones: **82% agreement, about 2.6 particles off per image**,
  on **10 images from a public dataset**.

---

## 0:00 – 0:05 · Title (5 s)
**Mithuna:**
> Hi, we are Team ArchiTechs, and this is HydroLoop.

## 0:05 – 0:30 · The problem (25 s)
**Mithuna:**
> Microplastics are tiny pieces of plastic, smaller than five millimetres. They come from clothes
> and packaging, and they end up in rivers, lakes and even drinking water. Today, counting them
> usually needs a lab microscope and hours of work. We want a low-cost way to spot them automatically, and act on it.

## 0:30 – 1:00 · How HydroLoop works (30 s)
**Monika:**
> A water sample is caught on a white filter. A camera takes a picture. Our software
> finds the particles and counts them. The count goes over Wi-Fi to an ESP32, which turns
> a pump and filter on when the count is high. Green parts work in software today, tested on images. Blue is simulated.
> Yellow parts, like the pump and the solar panel, are planned.

## 1:00 – 2:00 · Detection results (60 s)
**Sibisakthivel:**

*1:00 – 1:30 (detection clip)*
> This is our particle counter, built with OpenCV. For each microscope image, it finds every particle it can
> see. Green outlines are fragments. Blue outlines are fibres: long, thin pieces. On the right you can see
> our count next to the count from expert labels. Sometimes we are spot on, sometimes we count a few extra.

*1:30 – 1:48 (three side-by-side images)*
> Here are three examples side by side. In image twenty, both counts are seventeen. In the others, we are
> one or two off.

*1:48 – 2:00 (summary chart)*
> Across ten labelled images from a public dataset, our counts agree about eighty-two percent, around two
> to three particles off per image.

## 2:00 – 2:40 · The AI model, and why we don't quote its accuracy (40 s)
**Vikash:**

*2:00 – 2:20 (YOLO example)*
> We also trained a small AI model called YOLO, version eight, in Google Colab. It learns four kinds of
> particles: fibres, films, fragments and pellets. But we are not quoting its accuracy yet.

*2:20 – 2:40 (leakage)*
> When we checked the dataset, we found that every test image has an almost identical copy in the training
> images. Same slide, same particles. So testing on them would only show what the model remembers.
> We will test it on our own samples instead.

## 2:40 – 3:40 · ESP32 simulator (60 s)
*Caption on screen: "Simulator of the planned ESP32 logic - hardware being sourced".*

**Monika** *(2:40 – 3:10)*:
> While we wait for the hardware, we built a simulator of the ESP32. It receives the same message our camera
> software will send. Here we play a scripted sequence of counts. As the count climbs past ten, the
> simulated pump switches on.

**Mithuna** *(3:10 – 3:40)*:
> Now the filter is catching the particles, so the count falls. When it drops to three or fewer, the pump
> switches off. Having two limits stops the pump flickering on and off. Next, we will run this same logic on
> the real ESP32.

## 3:40 – 4:05 · Limitations (25 s)
**Vikash:**
> To be honest about version zero: we tested on only ten microscope images. We find only about one in four
> fibres as fibres. We count suspected microplastics, so we can't yet tell plastic from sand. The ESP32 and
> pump are simulated, and the AI model has no fair test yet.

## 4:05 – 4:30 · Next steps (25 s)
**Sibisakthivel:**
> For version one: Nile Red dye, which makes plastic glow, so we can tell it apart from other particles.
> Testing on our own water samples. Building the real ESP32 and pump loop. And running it all on solar power.

## 4:30 – 4:40 · Thank you (10 s)
**Mithuna:**
> Thank you to our mentor, P Preetha, for guiding us.

**All together:**
> Thank you!

---

### Recording tips
- Record each speaker's lines separately (phone voice memo is fine), in a quiet room, phone about 20 cm away.
- Watch the draft video while you read, so you can match the timing.
- If a line runs long, cut words rather than speaking faster.
- Image credit is on screen; you don't need to read it out.
