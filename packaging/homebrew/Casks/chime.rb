cask "chime" do
  arch arm: "arm64"

  version "0.40.0"
  sha256 "02a557da47f43c285fba2f50fbe3d2f82cb364fae42f731ee29db1d4c0a0dbd1"

  url "https://github.com/tyrchen/chime/releases/download/v#{version}/Chime-v#{version}-macos-#{arch}.pkg",
      verified: "github.com/tyrchen/chime/"
  name "Chime"
  desc "100% offline Apple Silicon neural Chinese Pinyin IME & bilingual voice dictation"
  homepage "https://tyrchen.github.io/chime/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :sonoma"
  depends_on arch: :arm64

  pkg "Chime-v#{version}-macos-#{arch}.pkg"

  uninstall pkgutil: "app.tyrchen.inputmethod.Chime.pkg",
            quit:    "app.tyrchen.inputmethod.Chime"

  zap trash: [
    "~/Library/Application Support/Chime",
    "~/Library/Input Methods/Chime.app",
    "~/Library/Preferences/app.tyrchen.inputmethod.Chime.plist",
  ]
end
