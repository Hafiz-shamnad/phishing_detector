"""Names that scam links often copy, with the domains they really use."""

BRANDS = {
    'paypal': 'paypal.com paypal.me paypalobjects.com paypal-corp.com', 'apple': 'apple.com', 'icloud': 'icloud.com apple.com',
    'microsoft': 'microsoft.com microsoftonline.com', 'outlook': 'outlook.com microsoft.com office.com', 'office365': 'office.com microsoft.com office365.com',
    'onedrive': 'live.com microsoft.com onedrive.com', 'sharepoint': 'sharepoint.com microsoft.com',
    'google': 'google.com googleblog.com googleapis.com googleusercontent.com google.dev withgoogle.com goo.gl', 'gmail': 'gmail.com google.com',
    'youtube': 'youtube.com youtu.be', 'facebook': 'facebook.com fb.com', 'instagram': 'instagram.com', 'whatsapp': 'whatsapp.com wa.me',
    'telegram': 'telegram.org t.me telegram.me', 'linkedin': 'linkedin.com', 'twitter': 'twitter.com x.com', 'tiktok': 'tiktok.com',
    'netflix': 'netflix.com', 'spotify': 'spotify.com', 'amazon': 'amazon.com amazonaws.com amazon.jobs amazon.science aboutamazon.com',
    'ebay': 'ebay.com', 'walmart': 'walmart.com', 'adobe': 'adobe.com', 'dropbox': 'dropbox.com', 'docusign': 'docusign.com docusign.net',
    'github': 'github.com github.io github.dev github.blog', 'discord': 'discord.com discord.gg discordapp.com', 'steam': 'steampowered.com', 'steamcommunity': 'steamcommunity.com',
    'roblox': 'roblox.com', 'coinbase': 'coinbase.com', 'binance': 'binance.com', 'metamask': 'metamask.io', 'trezor': 'trezor.io', 'ledger': 'ledger.com',
    'blockchain': 'blockchain.com', 'kraken': 'kraken.com', 'trustwallet': 'trustwallet.com', 'revolut': 'revolut.com', 'wellsfargo': 'wellsfargo.com', 'chase': 'chase.com',
    'citibank': 'citi.com citibank.com citibank.co.in', 'hsbc': 'hsbc.com hsbc.co.uk hsbc.co.in', 'barclays': 'barclays.co.uk barclays.com', 'santander': 'santander.com santander.co.uk',
    'americanexpress': 'americanexpress.com', 'mastercard': 'mastercard.com', 'dhl': 'dhl.com', 'fedex': 'fedex.com', 'usps': 'usps.com', 'ups': 'ups.com',
    'sbi': 'sbi.co.in onlinesbi.sbi sbi.bank.in', 'onlinesbi': 'onlinesbi.com onlinesbi.sbi', 'hdfcbank': 'hdfcbank.com hdfcbank.net hdfc.bank.in', 'hdfc': 'hdfcbank.com hdfc.com hdfc.bank.in',
    'icicibank': 'icicibank.com icici.bank.in', 'icici': 'icicibank.com icici.bank.in', 'axisbank': 'axisbank.com axis.bank.in', 'kotak': 'kotak.com kotak.bank.in', 'paytm': 'paytm.com',
    'phonepe': 'phonepe.com', 'flipkart': 'flipkart.com', 'irctc': 'irctc.co.in irctc.com', 'aadhaar': 'uidai.gov.in', 'uidai': 'uidai.gov.in',
    'shopee': 'shopee.com shopee.sg shopee.co.id shopee.com.my', 'lazada': 'lazada.com lazada.sg', 'garena': 'garena.com garena.sg', 'freefire': 'garena.com ff.garena.com',
    'telekom': 'telekom.com telekom.de telekom.hu', 'vodafone': 'vodafone.com vodafone.in', 'booking': 'booking.com', 'airbnb': 'airbnb.com', 'vinted': 'vinted.com',
    'allegro': 'allegro.pl', 'evri': 'evri.com', 'royalmail': 'royalmail.com', 'correos': 'correos.es', 'exodus': 'exodus.com', 'phantom': 'phantom.app phantom.com',
    'tokenpocket': 'tokenpocket.pro', 'uniswap': 'uniswap.org', 'opensea': 'opensea.io', 'indiapost': 'indiapost.gov.in', 'incometax': 'incometax.gov.in', 'airtel': 'airtel.in airtel.com', 'jio': 'jio.com',
}
BRANDS = {name: set(domains.split()) for name, domains in BRANDS.items()}
OFFICIAL = set().union(*BRANDS.values()) | {'live.com', 'office.com', 'messenger.com', 'meta.com', 'gov.in'}

# These run their own site in most countries, such as amazon.in and google.co.uk
COUNTRY_SITES = {'amazon', 'google', 'ebay', 'hsbc'}

WARNING_WORDS = set('''login signin logon verify verification secure security account accounts update confirm unlock
suspended billing invoice payment pay refund wallet kyc reward rewards bonus claim prize gift airdrop support helpdesk
recover recovery password auth authenticate webmail banking netbanking tracking parcel delivery mining soporte suporte ayuda cliente verificar clone'''.split())

# Endings that are cheap or free to register and turn up often in abuse reports
RISKY_ENDINGS = set('''zip mov top xyz tk ml ga cf gq icu cyou sbs cfd rest click link buzz quest monster bond lol
live shop online site website space fun work support loan win bid stream download racing review country kim men cam'''.split())
VERY_RISKY_ENDINGS = set('zip mov top tk ml ga cf gq icu cyou sbs cfd bond click buzz rest quest monster loan win bid'.split())

# Real names that sit one letter away from a brand or contain one
NOT_COPIES = {'cloud', 'pcloud', 'hicloud', 'qcloud', 'paypay', 'stream', 'team', 'bookings', 'cooking'}

# Anyone can publish here in minutes, without buying a name
FREE_HOSTING = set('''pages.dev workers.dev github.io gitlab.io vercel.app netlify.app web.app firebaseapp.com herokuapp.com onrender.com
surge.sh glitch.me replit.app repl.co weebly.com wixsite.com wixstudio.com blogspot.com wordpress.com webflow.io framer.app framer.website gitbook.io
systeme.io my.canva.site godaddysites.com square.site mystrikingly.com jimdosite.com webador.com carrd.co notion.site r2.dev
amazonaws.com azurewebsites.net web.core.windows.net cloudfront.net duckdns.org ngrok.io ngrok-free.app trycloudflare.com lovable.app
fly.dev deno.dev tiiny.site typedream.app myshopify.com zapier.app 000webhostapp.com infinityfreeapp.com vh.net.pl ipfs.io dweb.link'''.split())

SHORTENERS = set('''bit.ly tinyurl.com t.co goo.gl ow.ly is.gd buff.ly cutt.ly rb.gy shorturl.at rebrand.ly t.ly tiny.cc
v.gd s.id lnkd.in bl.ink soo.gd qr.co qrco.de shorter.me u.to clck.ru did.li tr.ee urlz.fr dub.sh short.gy'''.split())
