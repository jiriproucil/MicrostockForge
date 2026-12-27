# MicrostockForge

[English](#guide-en) · [Česky](#guide-cs) · [JPml.blog](https://jpml.blog/microstockforge/)

<a name="guide-en"></a>

## English

Prepare a batch of photographs for Adobe Stock and Shutterstock. Select images in the library, edit titles, descriptions and keywords, then export JPEG copies with embedded metadata. Each batch comes with a separate CSV file for each agency.

Manual edits and exports run on your computer. You can also upscale the images or use AI to draft descriptions and keywords.

![Photo library with thumbnails and an editor for titles, descriptions and keywords](assets/en/library.png)

*Edit the selected photos in the panel on the right while keeping the rest of the shoot in view.*

### Download and run

Extract the [Windows x64 ZIP](https://github.com/jiriproucil/MicrostockForge/releases/latest/download/MicrostockForge-Windows-x64.zip) into a new writable folder and run `Start.bat`. The first run downloads Python, the photo libraries and ExifTool. For local AI, close the app and run `Start-with-local-AI.bat`. The additional libraries take several GB.

You may download, install and use the released program free of charge for personal and professional purposes, including commercial work. This permission excludes modification and redistribution. All other rights are reserved. Third-party components retain their own licenses.

### Run from source

1. Install 64-bit [Python](https://www.python.org/downloads/) 3.10, 3.11 or 3.12. On Windows, select **Add python.exe to PATH** in the installer.
2. In the application repository, open the [latest release](https://github.com/jiriproucil/MicrostockForge/releases/latest) and download **Source code (zip)**. Extract the archive to a separate writable folder.
3. Open the folder containing `app.py` and use the launcher for your system. The first launch requires internet access and free disk space. The launcher creates a dedicated Python environment and installs the libraries and ExifTool for writing metadata.

| System | How to start |
| --- | --- |
| Windows | Double-click `Start.bat`. |
| macOS | Run `bash Start.command` in Terminal. ExifTool requires Perl. |
| Linux | Run `bash Start.sh` in a terminal in your desktop session. You need Tk, venv and Perl. |

You can switch languages in **Settings**. If the app opens in Czech, choose **Nastavení → Jazyk rozhraní → English**.

### Your first export without AI

Start with a folder containing a few photos. The app supports JPEG, PNG, WebP, TIFF, BMP, HEIF/HEIC and selected camera RAW formats.

1. Click **Open folder…** (`Ctrl+O`). The library shows photos directly inside that folder and reads their existing metadata. Double-click a thumbnail for a larger preview.
2. Select a photo. On the right, enter a **Title** such as “Morning mist over a river” and at least one **keyword**. Separate keywords with commas, for example `mist, river, morning, landscape`. The **Description** is optional.
3. Click **Save edits** (`Ctrl+S`). You can save an unfinished draft. Use the **Ready** filter to find photos that are ready for export.
4. Select the finished photos and click **Export selection**. Open the `JPG-v3` subfolder to find your JPEG copies and two CSV files. The filenames in the CSVs match the exported images. Your original photos stay unchanged.

Before uploading to an agency, check the titles, keyword order and any required categories. If the app skipped a photo, open **Activity** to find out why.

### Edit a whole shoot

Hold `Ctrl` and click to add individual images, or use `Shift` to select a range. If the photos have different titles and you want to give them the same keywords, check **Mixed values · replace for all** only in the keywords field. Each photo keeps its own title.

Put the most important keywords first. The editor accepts a title of up to 70 characters, a description of up to 250 characters and up to 50 distinct keywords.

| CSV file | What the app writes |
| --- | --- |
| Adobe Stock | The title and the first 49 keywords. |
| Shutterstock | The first 200 characters of the description and up to 50 keywords. If the description is empty, the app uses the title. |

### Upscaling and metadata suggestions

Select photos and open **Process selection…**. Choose a task under **Operation**.

- **Generate metadata** suggests titles, descriptions and keywords. The app asks before replacing existing text.
- **Upscale images** lets you choose 2×, 3× or 4× magnification when processing locally.
- **Complete process** combines the steps you select. You can create a new image from a prompt, upscale photos and fill in missing metadata. The app keeps your saved text and drafts.

![Processing panel with options for upscaling and generating metadata](assets/en/processing.png)

*Choose a model and a processing mode for each step independently.*

**Offline** processing requires an initial model download and enough memory. If the selected graphics processor is unavailable, try **Advanced options → Compute device → Auto** or **CPU**. CPU processing can take longer.

**Online** processing requires a provider key in **Settings**. The app sends the relevant image or prompt to that service. The provider may charge for a request submitted before you stopped the batch.

Click **Run for selection**. When processing finishes, review the suggestions in the library, correct any mistakes and click **Export selection**.

### Check a folder from the command line

From the program folder, use the Python environment created by the launcher to run `python bot.py list "photos" --filter missing`. Replace `photos` with your folder path. This lists photos that have no metadata and no reported issues, without saving changes. See `python bot.py edit --help` or `python bot.py export --help` for the next steps. Both commands preview the plan by default and write changes only with `--apply`.

### Keep your work together

The library saves drafts and edits in the hidden `.microstockforge-v3` subfolder. When moving to another drive, copy the entire photo folder, including that subfolder and `JPG-v3`. If accented characters look wrong in an older photo, click **Choose IPTC encoding…** and select the correct sample before editing.

---

<a name="guide-cs"></a>

## Česky

Připravte celou sérii fotografií pro Adobe Stock a Shutterstock. V jedné knihovně vyberete snímky, doplníte názvy, popisy a klíčová slova a vytvoříte kopie JPEG s vloženými metadaty. Ke každé dávce dostanete samostatný soubor CSV pro každou fotobanku.

Ruční úpravy a export probíhají na vašem počítači. Volitelně můžete obrázky zvětšit nebo si nechat navrhnout popisky pomocí AI.

![Knihovna fotografií s náhledy a editorem názvu, popisu a klíčových slov](assets/cs/library.png)

*Vpravo upravujete metadata právě vybraných snímků. V galerii můžete dál porovnávat záběry z celé série.*

### Stažení a spuštění

Rozbalte [ZIP pro Windows x64](https://github.com/jiriproucil/MicrostockForge/releases/latest/download/MicrostockForge-Windows-x64.zip) do nové zapisovatelné složky a spusťte `Start.bat`. Při prvním spuštění se stáhne Python, knihovny pro práci s fotografiemi a ExifTool. Pro místní AI aplikaci zavřete a spusťte `Start-with-local-AI.bat`. Další knihovny zaberou několik GB.

Vydaný program si můžete zdarma stáhnout, nainstalovat a používat pro osobní i pracovní účely včetně komerční práce. Povolení nezahrnuje úpravy ani další šíření programu. Ostatní práva zůstávají vyhrazena. Pro součásti třetích stran platí jejich vlastní licence.

### Spuštění ze zdrojů

1. Nainstalujte 64bitový [Python](https://www.python.org/downloads/) 3.10, 3.11 nebo 3.12. Ve Windows při instalaci zaškrtněte **Add python.exe to PATH**.
2. V repozitáři programu otevřete [nejnovější vydání](https://github.com/jiriproucil/MicrostockForge/releases/latest) a stáhněte **Source code (zip)**. Archiv rozbalte do samostatné složky, do které můžete zapisovat.
3. Ve složce se souborem `app.py` použijte příslušný spouštěč. Při prvním spuštění potřebujete internet a volné místo na disku. Spouštěč vytvoří vlastní prostředí Pythonu a připraví knihovny i nástroj ExifTool pro zápis metadat.

| Systém | Spuštění |
| --- | --- |
| Windows | Poklepejte na `Start.bat`. |
| macOS | V terminálu spusťte `bash Start.command`. Pro ExifTool je potřeba Perl. |
| Linux | V grafickém prostředí spusťte v terminálu `bash Start.sh`. Potřebujete Tk, venv a Perl. |

Jazyk rozhraní můžete změnit v **Nastavení**. Pokud se program otevře anglicky, zvolte **Settings → Interface language → Čeština**.

### První export bez AI

Na vyzkoušení si připravte složku s několika fotografiemi. Program pracuje s JPEG, PNG, WebP, TIFF, BMP, HEIF/HEIC a vybranými formáty RAW.

1. Klikněte na **Otevřít složku…** (`Ctrl+O`). Knihovna zobrazí snímky přímo v této složce a načte jejich stávající metadata. Poklepáním na miniaturu zvětšíte náhled.
2. Vyberte jeden snímek. Vpravo vyplňte **Název**, například „Ranní mlha nad řekou“, a alespoň jedno **klíčové slovo**. Více výrazů oddělte čárkami, třeba `mlha, řeka, ráno, krajina`. **Popis** je volitelný.
3. Klikněte na **Uložit úpravy** (`Ctrl+S`). Uložit lze i rozepsaný koncept. Hotové snímky snadno najdete pomocí filtru **K exportu**.
4. Vyberte hotové snímky a klikněte na **Exportovat výběr**. V podsložce `JPG-v3` najdete kopie JPEG a dvě tabulky CSV. Názvy souborů v tabulkách odpovídají výstupním snímkům. Originály zůstanou beze změny.

Před nahráním do fotobanky zkontrolujte názvy, pořadí klíčových slov a případné požadované kategorie. Pokud aplikace některou fotografii přeskočila, otevřete **Protokol** a podívejte se na důvod.

### Jak popsat celou sérii

Podržte `Ctrl` a klikáním přidejte jednotlivé snímky. Pomocí `Shift` vyberete souvislou řadu. Pokud mají snímky například různé názvy, ale chcete jim přidělit stejná klíčová slova, zaškrtněte **Různé hodnoty · nahradit všem** jen u klíčových slov. Názvy zůstanou zachované.

Nejdůležitější výrazy dejte na začátek. Editor přijímá název do 70 znaků, popis do 250 znaků a až 50 různých klíčových slov.

| Soubor CSV | Co do něj program zapíše |
| --- | --- |
| Adobe Stock | Název a prvních 49 klíčových slov. |
| Shutterstock | Prvních 200 znaků popisu a až 50 klíčových slov. Když popis chybí, použije se název. |

### Zvětšení a návrhy metadat

Vyberte fotografie a otevřete **Zpracovat výběr…**. V nabídce **Operace** zvolte požadovaný postup.

- **Generovat metadata** navrhne názvy, popisy a klíčová slova. Před nahrazením stávajících textů se program zeptá.
- **Zvětšit obrázky** umožní při místním zpracování zvolit dvojnásobné, trojnásobné nebo čtyřnásobné zvětšení.
- **Kompletní proces** spojí vybrané kroky. Můžete vytvořit nový obrázek ze zadání, zvětšit snímky a doplnit chybějící metadata. Uložené texty a koncepty zůstanou zachované.

![Panel zpracování s volbami pro zvětšení a tvorbu metadat](assets/cs/processing.png)

*Pro každý krok můžete samostatně vybrat model a způsob zpracování.*

**Offline** vyžaduje při prvním použití stažení vybraného modelu a dostatek paměti. Pokud vybraná grafická karta není dostupná, zkuste **Pokročilé volby → Výpočetní zařízení → Automaticky** nebo **CPU**. Zpracování na procesoru může trvat déle.

**Online** vyžaduje klíč vybrané služby v **Nastavení**. Službě se odesílá potřebný obrázek nebo zadání. Poskytovatel může účtovat i požadavek, který už byl odeslán před zastavením dávky.

Klikněte na **Spustit pro výběr**. Po dokončení zkontrolujte návrhy v knihovně, upravte případné nepřesnosti a použijte **Exportovat výběr**.

### Kontrola celé složky z příkazového řádku

V prostředí Pythonu připraveném spouštěčem spusťte ve složce programu `python bot.py list "fotky" --filter missing`. Místo `fotky` zadejte cestu ke své složce. Příkaz vypíše snímky bez metadat, u kterých program nezjistil chybu. Nic neukládá. Pro další práci použijte `python bot.py edit --help` nebo `python bot.py export --help`. Oba příkazy nejprve zobrazí plán, změny zapíšou až s volbou `--apply`.

### Jak zachovat rozpracovanou práci

Knihovna ukládá koncepty a úpravy do skryté podsložky `.microstockforge-v3`. Při přenosu na jiný disk zkopírujte celou složku fotografií včetně této podsložky i `JPG-v3`. Pokud u staršího snímku vidíte poškozenou diakritiku, ještě před úpravami klikněte na **Zvolit kódování IPTC…** a vyberte správnou ukázku.

[↑ English](#guide-en) · [↑ Česky](#guide-cs)

---

jiriproucil <j.proucil@gmail.com>
